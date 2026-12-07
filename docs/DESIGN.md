# 系统设计与工程架构 (`kayak_river_rank`)

## 1. 业务背景与目标

峡谷皮划艇漂流调度需要在开漂前为不同技术等级（`Class II` 至 `Class V`）的划手从候选河段中选出兼具安全性、体验多样性与水文时效性的推荐序列。上游梯级水库泄洪、支流极端暴涨水情、监测站传感器缺测哨兵值以及同难度连续排布，都会直接影响河段放行决策的可靠性。本工程以 Python 3.11 纯标准库构建一套可独立验证的精排、安全门控、难度打散、泄水重排及策略版本审计后端服务。

## 2. 分层结构与模块边界

代码采用 `src/kayak_river_rank` 包布局，顶层包含持久化基础设施（`wal_db.py`）、流水线编排（`rank_pipeline.py`）、HTTP 服务端（`http_server.py`）与 CLI 入口（`cli.py`），内部划分为八个物理独立的业务子包，依赖关系呈严格有向无环图（DAG）：

- `paddler_ctx_prep`：负责划手认证等级、河段急流符号解析、前导零字符串编号保持及脏数据哨兵清洗。
- `rapid_welford_norm`：基于单趟 Welford 算法统计落差、流速、流量、水温与回水潭密度分布，输出冻结参考快照与零方差保护后的标准分。
- `flow_safety_ranker`：计算多维度安全与适航 logits，通过平移 LogSumExp/Softmax、Helmholtz 自由能 OOD 拒识及掩码批不变性推理完成候选打分。
- `spillway_win_rerank`：解析多时区水库泄洪公告与洪水波到达滞后，按严格半开区间 `[start, end)` 拦截危险河段并计算水文站观测时效衰减权重。动态安全缓冲结合通告洪峰强度、观测时效与实测上涨率，强洪峰额外施加前导缓冲提前封段；版本化大坝通告经单调序号校验接入，乱序旧通告永不覆盖新版，接受即级联失效缓存。
- `grade_div_mixer`：结合 `Decimal` 最大余额法与滑动窗口连屏约束，在守恒配额内完成急流等级均衡打散。
- `river_policy_vault`：依托 SQLite WAL 事务维护策略版本号、`config_hash` 与回滚历史，并在变更时向下游三个缓存模块广播失效信号。
- `kayak_rank_journal`：记录带有 `prev_hash` 与 `entry_hash` 的调度流水，并支持 `os.replace` 原子 JSON 导出。
- `rapid_rank_eval`：离线评估 `NDCG@K`、`MRR@K`、急流等级分布熵、危险窗泄漏率与空切片安全指标。

模块间仅通过各自公开的 `contracts.py`、`service.py` 与 `__init__.py` 门面协作，不出现跨子包私有实现引用或循环依赖。

## 3. 关键数值与时空不变式

- **零方差与极端量级数值保护**：`rapid_welford_norm` 在分母计算中引入 `eps` 下界并识别常数序列；`flow_safety_ranker` 对 logits 执行局部最大值平移后再求指数，确保 `±500` 量级输入不溢出且与高精度 `Decimal` 基线误差在 `1e-9` 以内。
- **单条与拼批评分一致性**：`flow_safety_ranker` 在推理期只引用冻结的 Welford 参考统计量，不对请求批次动态求均值方差，并对 `valid_mask=False` 的填充槽位完全隔离，使单条与拼批同一河段的输出差值严格小于 `1e-12`。
- **严格半开泄洪区间与时区归一化**：`spillway_win_rerank` 将 `Z` 与偏移时区统一转换至 UTC，对上游泄洪窗叠加河段传播滞后与安全缓冲后使用 `[start, end)` 判定，确保紧邻释放结束时刻 `t == end` 的放行与相邻时段衔接不误杀、起始时刻 `t == start` 不漏放。
- **动态安全缓冲的非对称封段**：缓冲宽度由通告 `peak_discharge_cms`（峰值越强越宽，并仅对超过强洪峰参考流量的窗口生成前导缓冲，实现强洪峰更早封段）、水文站观测龄期（观测越宽越保守）与实测流量相对适航上限的上涨比例共同决定，并钳制在策略上下限内；小泄水无前导缓冲，保留临窗可漂河段。每个决策回传带符号 `safety_margin_minutes`、最紧窗口 ID 与实际前/后缓冲，供排单侧审计安全余量。
- **航程级风险窗剔除**：给定 `trip_duration_minutes` 时，以下水时刻到航程结束的半开航程区间与有效危险窗求交，任何交叠（含航程中途到来的洪峰）均剔除该河段，负安全余量等于交叠时长。
- **通告单调序号与即时失效**：泄水通告以 `(dam_id, advisory_sequence)` 标识，内存态与 SQLite WAL 双重校验单调递增；`BEGIN IMMEDIATE` 事务保证跨进程乱序写入被拒（`StaleSpillwayAdvisoryError` → HTTP `409`）。接受新通告即清空重排缓存并递增持久化 `spillway_advisory_epoch`，缓存键含该 epoch，旧通告下的结果不可能在新版下命中。
- **观测时效排序单调性**：重排得分 `base * (0.65 + 0.35 * 0.5^(age/half_life))` 对观测龄期严格单调不增；基础分相同时，排序再以观测龄期升序、河段 ID 兜底，确保观测越旧重排名次绝不更高。
- **配额绝对守恒**：`grade_div_mixer` 全程采用 `Decimal` 运算与带供应上限的迭代余数重分配，保证最终各急流等级分配之和严格等于 `min(top_k, 有效候选总数)`。

## 4. 状态持久化与配置生效机制

系统通过 `wal_db.py` 配置 SQLite `PRAGMA journal_mode=WAL` 与 `busy_timeout=5000`。策略发布与回滚均在 `BEGIN IMMEDIATE` 写锁事务内比对 `expected_version` 与当前激活版本号，若并发客户端提交过期版本则回滚事务并返回冲突错误。提交成功后版本号单调递增并生成新的规范 `config_hash` 与 `cache_epoch`，`river_policy_vault` 随即同步调用 `flow_safety_ranker`、`spillway_win_rerank` 与 `kayak_rank_journal` 的缓存失效方法，记录广播回执并清理旧策略下的缓存条目。

## 5. 可观测性与测试验证策略

HTTP 服务暴露 `/healthz`（返回当前激活策略版本、`config_hash`、`cache_epoch` 及各模块缓存命中与失效计数）与 `/routes` 清单。每个业务子包均配备独立 `unittest` 测试文件（单模块不少于 6 条测试），另设端到端集成测试验证正常排单、脏数据退化、并发版本冲突、级联缓存失效、原子导出与离线评测全流程。
