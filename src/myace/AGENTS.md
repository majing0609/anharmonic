# myace — tutorial 配套的工具层包

> **权威源**：[根 AGENTS.md](../../AGENTS.md)

## 职责边界

**做什么**：提供 dataset 构建、I/O、ACE 评估、候选筛选与少量辅助工具。
**不做什么**：不承担完整拟合框架职责，不替代 `python-ace` / pacemaker / calphy。
**消费者**：`docs/tutorial.md`、CLI 用户、Python 调用者、维护者。

## 成员清单

| 模块/文件 | 职责 |
|-----------|------|
| `__init__.py` | 轻量入口，暴露高层 API，并通过懒加载避免过早拉起重依赖 |
| `data_processing.py` | `build_dataset(...)` 与输入数据解析主逻辑 |
| `io.py` | 标准 DataFrame 读写、导出、parquet 转换、ACE calculator 装载 |
| `active_learning.py` | 结构评估、gamma 相关选择、`evaluate_and_select(...)` |
| `cli/` | `collect-data` 与 `ace-learn` 的命令行入口 |
| `utils.py` | 共用工具函数与部分扩展工作流辅助逻辑 |
| `plotting.py` | 可选绘图分析工具 |
| `calculators.py` | 高级 / 扩展 calculator 适配层 |
| `active_state/` | 主动学习状态管理与扩展能力 |

## 隐性知识

### 基础导入必须尽量轻
- **现象**：用户可能只想做 parquet 转换或 dataset 构建
- **真相**：`__init__.py` 已经做了懒加载，避免 `import myace` 立刻要求完整 ACE 环境
- **错误后果**：如果把重依赖重新提到顶层 import，基础用例会直接失效

### CLI 是最敏感的公开接口
- **现象**：内部模块很多，但 tutorial 主要依赖两个命令
- **真相**：`collect-data` 和 `ace-learn` 的参数与行为比内部函数名更需要稳定
- **错误后果**：改 CLI 不同步文档，会直接打断 tutorial

### 高级模块不是主路径
- **现象**：`calculators.py`、`active_state/`、`utils.py` 中有更多历史能力
- **真相**：它们当前保留是为了源码资产完整，不代表它们是公开主入口
- **错误后果**：如果把这些模块写成主推荐接口，包边界会再次失控

---

**最后更新**: 2026-04-15
