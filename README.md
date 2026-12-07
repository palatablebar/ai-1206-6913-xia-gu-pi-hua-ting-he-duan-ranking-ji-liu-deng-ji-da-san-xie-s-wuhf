> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Kayak River Rank (`kayak_river_rank`)

峡谷皮划艇河段精排与急流等级打散及上游泄水流量窗口重排服务（Python 3.11 纯标准库实现）。

## 核心能力

- **划手请求与水文清洗 (`paddler_ctx_prep`)**：规范化急流等级（`Class II`–`Class V` / `III+` / `class 4`），保留河段/水文站前导零字符串编号，拦截哨兵值（`-999`、`N/A`、`null`、`NaN`）并按划手等级过滤超限河段。
- **单趟 Welford 水文标准化 (`rapid_welford_norm`)**：在线单趟计算落差、流速、流量、水温与回水潭密度的均值与方差，支持 Chan 并行归并，使用 `eps` 防零方差除零并提供冻结基准快照。
- **水文安全精排与异常水情拒识 (`flow_safety_ranker`)**：基于平移 LogSumExp 与温度缩放 Softmax 稳定计算 `±500` 量级 logits，结合 Helmholtz 自由能拦截极端暴涨/异常水情（OOD），通过冻结参考统计量与 `valid_mask` 掩码隔离实现单条与拼批严格一致的评分。
- **急流等级配额与滑动窗口打散 (`grade_div_mixer`)**：采用 `Decimal` 最大余额法严格守恒分配各急流等级名额，并结合滑动窗口约束避免同等级河段连屏出现。
- **泄水危险半开窗重排与动态安全缓冲 (`spillway_win_rerank`)**：将多时区时间戳统一归一化至 UTC，考虑洪水波传播滞后后按严格左闭右开 `[release_start, release_end)` 剔除泄洪危险河段，并对水文站观测时效施加指数衰减加权。安全缓冲结合通告洪峰强度（强洪峰加前导缓冲、提前封段）、观测龄期与实测上涨率动态计算并钳制，决策回传带符号安全余量；版本化大坝通告按单调序号接入，乱序旧通告拒绝且不覆盖新版，接受即级联清缓存，航程区间与风险窗交叠的河段一律剔除。
- **策略版本库与级联缓存失效 (`river_policy_vault`)**：基于 SQLite WAL `BEGIN IMMEDIATE` 事务执行策略发布与回滚，发现版本冲突抛出 `409 Conflict`，并在变更后广播新 `config_hash` 同步失效下游三模块缓存。
- **防篡改台账与原子导出 (`kayak_rank_journal`)**：按 SHA-256 哈希链持久化终排与剔除决策，并通过临时文件 `fsync` + `os.replace` 原子导出 JSON。
- **离线评测探针 (`rapid_rank_eval`)**：计算 `NDCG@K`、`MRR@K`、急流多样性归一化香农熵、连屏率、泄洪泄漏率与 OOD 召回/精确率，并安全处理空命中与零正样本切片。

## 快速运行

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行标准演示流程（正常排单 -> 策略换版 -> 回滚 -> 原子导出 -> 评测）
PYTHONPATH=src python3 -m kayak_river_rank.cli demo

# 运行脏数据与边界退化场景
PYTHONPATH=src python3 -m kayak_river_rank.cli degraded

# 启动标准库 HTTP API（默认监听 0.0.0.0:8000）
PYTHONPATH=src python3 -m kayak_river_rank.cli serve --host 0.0.0.0 --port 8000
```

## Docker Compose 部署

```bash
docker compose up -d --build
curl http://127.0.0.1:19413/healthz
curl http://127.0.0.1:19413/routes
docker compose down --remove-orphans
```

## 文档

- 架构与模块设计：[docs/DESIGN.md](docs/DESIGN.md)
- 数据契约与接口规范：[docs/SPEC.md](docs/SPEC.md)
