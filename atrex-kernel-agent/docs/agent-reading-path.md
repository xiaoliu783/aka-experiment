# Agent 阅读路径:从启动到执行的实际逻辑链

> 本文回答:agent 启动时**按什么顺序读什么**、每个仓库目录(`gpu-wiki/`、`reference/`、`skills/`、`tools/`)在其中扮演什么角色、阅读范围到哪一层。全部基于实际代码路径,非推测。

---

## 0. 会话如何启动(入口)

supervisor(`long_horizon/campaign.py` 的 `run()`)为每个 episode 起一个隔离 git worktree,然后:

1. `Campaign._link_runtime()`(`orchestrator/workspace_runtime.py:112`)往 worktree 里**软链** `tools/`、`reference/`、`skills/`、`reference-projects/` 四个仓库目录,并把 skills 安装进 `.claude/skills/`(或 `.qoder/`、`.agents/skills/`)的项目级发现根。
2. `Campaign._prompt()`(`long_horizon/campaign.py:683`)渲染 `orchestrator/prompts/episode.md`(full)或 `fast_episode.md`(fast)为系统 prompt。
3. `agent_runtime/adapter.py` 拼出启动命令(如 `claude --print --output-format stream-json ... <prompt>`)。

agent 的 `cwd` 就是这个 worktree,所以以下所有相对路径都是相对于 worktree。

---

## 1. 强制阅读顺序(硬性依赖链)

### 第一步:读 episode prompt(系统注入)

agent 收到的唯一"指令书"是渲染后的 episode prompt,它**明确点名下两件必须做的事**:

> "`skills/gpu-kernel-episode-loop/SKILL.md` defines the binding evidence loop for this episode: ... **Read that file now and execute its loop**; it is a requirement, not background reading."
> —— `orchestrator/prompts/episode.md:78`

同时 prompt 里通过占位符注入了该 episode 的具体绑定:

| 占位符 | 注入内容 |
|---|---|
| `{{EVALUATOR}}` | 本 episode 的唯一评测命令(fast 模式为拼好的 `sandbox.py --kind run ...` 字符串) |
| `{{HARDWARE}}` | `hardware_directive()` 生成的硬件 ground truth 块(警告"设备名可能伪造,信运行时 API") |
| `{{SANDBOX}}` | sandbox 边界说明 |
| `{{CONVERSION_DIRECTIVE}}` | Triton→Gluon 强制转换状态(若 stall 触发) |
| `{{AGENT_RUNTIME}}` | 本后端(Claude/Codex/Qoder/Pi)的 skills 发现路径说明 |
| `{{PLUGINS}}` | 启用的插件指令(见第三步) |

prompt 同时划死边界:每次 commit 只能含 `kernel.py`;禁止改 `test_kernel.py`/`profile_driver.py`/`reference.py`/`CLAUDE.md` 等 immutable 文件;禁止在宿主机直接跑 GPU 命令。

### 第二步:读 `skills/gpu-kernel-episode-loop/SKILL.md`(prompt 强制)

这是 prompt 唯一点名"现在就读"的文件,它定义了**本 episode 的工程循环骨架**:

1. **Reconstruct the incumbent**:读 `memory/v*.json`(canonical 成绩记录)、prior plans/profiles,从 memory 里的 `experience.experiments` 识别已走过的死路。
2. **Profile and localize**:按 vendor 选 profiler 包装脚本(NVIDIA→`profile_nvidia.sh`,AMD→`profile_kernel.sh`,Iluvatar→`profile_iluvatar.sh` 走 dev),永远跑 `profile_driver.py` 而非 `kernel.py`。
3. **Research progressively**:**按此顺序查知识**,见下。
4. **Plan**:写 `<PLAN_DRAFT>` → 用 `<PLAN_GENERATOR>`(后端原生 `/gen-plan` 或 `$gen-plan` skill)生成 `<PLAN_FILE>`。
5. **Implement and repair**:只改 `kernel.py`,失败就地修。
6. **Validate**:跑 sandbox `--kind run` 的 `test_kernel.py`。
7. **Record**:写 journal(`wiki_usage_status`/`wiki_query_ids` 在此记账)。

SKILL.md 第 3 步("Research progressively")规定的知识查询顺序是:

```
1. 启用的知识工具(plugin) — 先读 .atrex_plugins/instructions.md,跑 python3 tools/plugin.py list
2. reference-projects/ — 仅当插件缺失或不足
3. 公网一手来源 — 仅当本地都答不了
```

### 第三步:读 plugin 指令 → 查 gpu-wiki(条件触发)

SKILL.md 的"Enabled knowledge tools"具体落地就是 `plugins/gpu-wiki` 这个插件(`plugins/gpu-wiki/plugin.json`):

- agent 先读 worktree 里的 `.atrex_plugins/instructions.md`(由 plugin 渲染自 `plugins/gpu-wiki/instructions.md`),或跑 `python3 tools/plugin.py list` 看启用了哪些工具。
- 启用后,通过插件暴露的 `query` 工具(底层是 `plugins/gpu-wiki/adapter.py`,再调 `gpu-wiki/tools/query_nl.py`)做自然语言查询。
- 查询返回的就是 `gpu-wiki/kernel_wiki/records/` 和 `gpu-wiki/hardware_wiki/records/` 里符合 `retrieval.scope`(vendor/arch/dsl/operator_family)硬过滤的记录,**已剥离** `locator`/`links`/`evidence.raw`/`worth.track` 等引擎簿记层,agent 只看到自包含的 `payload` + `worth.gain`/`rank`。
- 对 Iluvatar BI-V150,典型返回就是我们之前看的 `records/doc/iluvatar/biv150/*` 那三条 doc 记录(无 Gluon、CUDA 移植坑、ixkn/ixsys 用法)。

**关键**:agent **从不直接读 `gpu-wiki/` 目录下的文件**——它通过插件 API 拿服务投影;`gpu-wiki/tools/` 是库维护者用的,不是 agent 的运行时读物。

### 第四步:读 `reference/` 下的操作指南(按需)

SKILL.md 第 2 步(profile)和第 6 步(validate)会按需引到 `reference/` 下的人读文档:

| 文件 | 何时读 |
|---|---|
| `reference/profile_guide.md` | 需要直接操作 ncu/rocprof/ixkn 时(含本次新增的 Iluvatar CoreX 章节) |
| `reference/README.md` | 判断"这个 vendor 该用哪个 profile 包装脚本"的索引 |
| `reference/CLAUDE.md` | **不是 agent 在 worktree 里读的那个**——它是 `workspace_init.sh:78` 和 `sol_seed.py:255` 在 campaign setup 阶段**复制**成 worktree 根的 `CLAUDE.md`(见下) |

### 第五步:worktree 根的 `CLAUDE.md`(行为约束,长期生效)

- **来源**:`reference/CLAUDE.md` 在 setup 阶段被复制到 worktree 根(native 路由走 `reference/workspace_init.sh:78`,SOL 路由走 `reference/sol_seed.py:255`)。
- **谁读它**:Claude Code 类 agent 会自动把 worktree 根的 `CLAUDE.md` 作为项目级记忆注入每次会话。
- **内容会变**:`orchestrator/optimization_policy.py:193` 会在 leaderboard/production 模式间重写其中的 policy block(`POLICY_BEGIN`/`POLICY_END` 标记之间)。
- **范围**:只管 agent 行为边界(哪些文件不能碰、遵循什么流程),不管硬件知识。

### 第六步(贯穿全程):读 `tools/` 下的脚本(当命令用,不当文档读)

`tools/` 对 agent 是**可执行命令**,不是阅读材料:

| 脚本 | agent 何时调 |
|---|---|
| `tools/sandbox.py` | 一切 GPU 命令的唯一通道(`--kind run`/`profile`/`dev`) |
| `tools/iteration_trace.py` | 每个工程阶段打 `phase-start`/`phase-end`/`source-read` 遥测点 |
| `tools/plugin.py` | 查启用了哪些知识工具 |
| `tools/profile_nvidia.sh`/`profile_kernel.sh`/`profile_iluvatar.sh` | 被 sandbox 在远端执行的 profiler 包装(agent 只在 sandbox 命令里引用,不在宿主机跑——guard 会杀会话) |
| `tools/extract_ttgir.py` 等 | TTGIR/SASS 静态分析(宿主机允许) |

---

## 2. 四个目录在 agent 视角的角色

| 目录 | agent 如何接触 | 性质 | 阅读范围 |
|---|---|---|---|
| `gpu-wiki/` | **间接**:经 `plugins/gpu-wiki` 的 `query` 工具返回服务投影 | 结构化知识库(strategy/anti-strategy/doc 等 8 类 JSON 记录) | agent 只见 `payload`+`worth.gain/rank`;`records/` 下的原始 JSON、`tools/`(维护脚本)、`schema/`(定义)都不读 |
| `reference/` | **直接读** `.md` 指南 + **间接用** `.py` harness(被复制/被 profiler 调) | 不可变 ground-truth(评测 harness、profiling 指南、数值套件) | 读 `profile_guide.md`/`README.md`;`test_kernel.py`/`profile_driver.py` 等只被命令调用,不许改;`CLAUDE.md` 被复制到 worktree 根后由运行时自动注入 |
| `skills/` | **直接读** `SKILL.md`(episode prompt 强制)+ 经项目级 skill 发现根调用 | 工程循环定义 | `gpu-kernel-episode-loop/SKILL.md` 必读;`gen-plan`/`gpu-kernel-baseline` 等按需被后端原生机制(`/gen-plan`、`$gen-plan`)调用 |
| `tools/` | **当命令执行**,不当文档读 | 可执行基础设施 | `sandbox.py`/`iteration_trace.py`/`plugin.py` 在命令里调用;profiler 包装脚本只在 sandbox 命令里被引用 |

---

## 3. 一句话逻辑链

```
supervisor 起 worktree → 软链 4 个目录 + 安装 skills → 渲染 episode prompt(注入命令/边界/插件指令)
  → agent 读 prompt(唯一指令书)
    → 读 skills/gpu-kernel-episode-loop/SKILL.md(prompt 强制的工程循环)
      → 循环内按序:读 memory → profile(经 sandbox 调 tools/ 下包装脚本,参考 reference/profile_guide.md)
        → 研究(经 plugin 查 gpu-wiki 服务投影,再 fallback 到 reference-projects/,再公网)
          → plan → implement(只改 kernel.py) → validate(sandbox 调 reference/ 下的 test_kernel.py 适配器)
            → journal 记账(含 wiki_usage 回写飞轮)
  → 全程 worktree 根的 CLAUDE.md(由 reference/CLAUDE.md 复制而来)作为行为约束背景常驻
```
