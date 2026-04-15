# anharmonic — 论文配套的 anharmonic free-energy workflow 仓库

> **本文件是项目的架构宪法与 AI 协作的单一入口。**

---

## 项目定位

这是一个围绕论文 workflow 组织的公开仓库。

核心目标有两层：

1. 用 `docs/tutorial.md` 作为论文配套的主叙事入口
2. 用 `src/myace/` 提供数据整理、ACE 评估、候选筛选等工具层能力

这个仓库不是 `python-ace` 的镜像，也不是旧 `myace` 工作母仓库的原样搬运。

## 架构约束

| 约束 | 规则 | 违反后果 |
|------|------|----------|
| 项目主线 | 仓库结构优先服务 `docs/tutorial.md` | 代码和文档会失去共同主轴 |
| 包管理 | 使用 `uv` + `pyproject.toml`，不要回退到 rye 风格 | 安装说明与项目骨架失配 |
| 上游依赖 | 不 vendor `python-ace` / `TensorPotential`，只在文档中说明安装策略 | 仓库重新变脏，公开分发困难 |
| `myace` 定位 | `myace` 是 workflow 工具层，不是整个科学流程本身 | 容易过度扩张包职责 |
| 文档语言 | 面向 GitHub 与论文读者的结构性文档默认用英文 | 公开读者体验不一致 |
| 许可证 | 当前沿用 `python-ace` 的 ASL | 忽视许可证边界会误导下游使用者 |

## 公开 API 边界

- 当前用户入口以 `collect-data`、`ace-learn`、`myace.build_dataset(...)`、`myace.evaluate_and_select(...)` 为主
- `docs/tutorial.md` 是工作流权威入口
- `docs/installation.md` 是依赖与环境策略权威入口
- `docs/myace.md` 解释 `myace` 在 workflow 中的角色，不承担全量历史 API 手册职责

## 协作规范

- **文档更新触发**：文件增删、CLI 变更、模块职责变化时，必须同步更新对应 AGENTS.md 或用户文档
- **对外表述**：README 与 `docs/` 中的用户文档优先保持英文
- **实现策略**：允许保留旧 `myace` 源码资产，但不要把历史安装壳层、离线材料、vendor 代码重新带回仓库

## 非显而易见的架构决策

### tutorial 是主轴，不是附录
- **现象**：仓库里既有 README，也有 `myace` 包代码
- **真相**：真正的第一入口是 `docs/tutorial.md`，README 和 `myace` 都在为它服务
- **错误后果**：如果把包结构当成主轴，文档会慢慢偏成工具库说明书

### `myace` 不是整个项目，只是工具层
- **现象**：源码目录里已经包含不少历史模块
- **真相**：对外最重要的是数据整理、评估、筛选三类能力；其余模块只是保留的扩展资产
- **错误后果**：AI 容易继续往 `myace` 里堆功能，削弱仓库的论文配套属性

### ACE 依赖故意不在 pyproject 里硬钉死
- **现象**：`pyproject.toml` 没有把 `pyace` / `tensorpotential` 当作默认依赖
- **真相**：这些依赖受 TensorFlow、CUDA、编译环境影响，安装策略必须交给 `docs/installation.md`
- **错误后果**：如果硬钉版本或塞回离线包，公开环境会更脆弱

## 文档治理

### 分形文档元规则

1. **密度优先**：宁可 20 行高密度，不要 200 行废话
2. **职责三要素**：每份结构文档都要写清楚做什么 / 不做什么 / 谁消费我
3. **父级链接**：子 AGENTS.md 必须指回本文件
4. **触发更新**：文件增删、接口变更、职责变化时同步更新
5. **少发明文档**：除非用户明确要求，否则不要继续发明新的中层文档类型

### 代码→文档回环（强制）

```
代码改完了？
  ├─ 文件增删或重命名？ → 更新所在目录的 AGENTS.md 成员清单
  ├─ 公开 API 变更？          → 更新 AGENTS.md 接口摘要
  ├─ 用户界面变更（CLI/UI/配置）？ → 更新 README 或 docs/
  ├─ 依赖关系变化？            → 更新 AGENTS.md 与 installation.md
  ├─ workflow 主线变化？       → 更新 docs/tutorial.md
  └─ 以上皆否                  → 不更新（纯内部重构无需同步）
```

### AGENTS.md 索引

| 路径 | 职责 |
|------|------|
| `/AGENTS.md` | 项目宪法（本文件） |
| `docs/AGENTS.md` | 文档层的职责边界与主从关系 |
| `src/myace/AGENTS.md` | `myace` 包的模块蓝图 |

---

**最后更新**: 2026-04-15
