# 跟踪议题：可靠工作流、MCP 接入与 DSH 对标

目标是验证业务副作用可恢复、外部工具可接入、框架升级可回归。编号为本地计划编号，发布后可替换为 GitHub issue 引用。

## 任务清单

- [x] [01 持久化工作流状态与人工审批](01-recovery.md)。SQLite 流程管理器支持按业务请求号打开流程、版本冲突检测和审批参数绑定。
- [x] [02 外部写操作幂等与结果核对](02-idempotency.md)。接入编排器任务执行入口，支持按原键重放、按键查询回执和人工核对。
- [x] [03 退款故障恢复](03-refund.md)。测试在三个故障点终止工作进程，并发重启后检查独立支付账本、审批人及终态。
- [x] [04 MCP stdio 工具接入](04-mcp.md)。独立订单服务覆盖工具发现、调用、参数错误、权限拒绝、超时和审计。
- [x] [05 编排与模型适配契约](05-contracts.md)。验证同步、异步和流式入口，以及 DeepSeek 多轮工具消息、流式分片与上游错误。
- [x] [06 客服任务离线评测](06-evals.md)。按本轮确认的离线范围，完成查单、审批退款、超时恢复三个场景，每个场景三次。DSH 真实模型对照延期。

## 复现和证据

Python 3.12 环境下从仓库根目录运行以下命令。

```bash
python -m pip install -e ".[dev,mcp]"
python -m pytest --cov=src --cov-report=term
python examples/customer_service_demo/evaluate.py --repeats 3
```

[离线原始报告](offline-results.json)记录九次独立试验的结果与耗时。退款场景每次有一次模拟审批和一笔支付记录。延迟包含本地服务和工作进程启动时间。模型、推理成本与 DSH 成绩未测。

| Python | LangGraph | langchain-openai | 编排与模型契约 |
|---|---|---|---|
| 3.12.14 | 1.2.23 | 1.8.4 | 52 项通过 |
| 3.12.14 | 1.2.24 | 1.8.5 | 52 项通过 |

[示例使用说明](../../examples/customer_service_demo/README.md)包含执行命令、人工审批入口和外部服务幂等约定。本地任务编号用于关联实现与验收。
