# 数据契约与接口规范 (`kayak_river_rank`)

## 1. 领域数据契约

### 1.1 划手调度请求 (`PreparedPaddlerRequest`)

| 字段 | 类型 | 说明 |
|---|---|---|
| `request_id` | `str` | 请求唯一编号，保留原始字符串格式 |
| `paddler_id` | `str` | 划手编号，严格保留前导零（如 `"00712"`） |
| `canonical_skill_grade` | `str` | 归一化急流认证等级（`Class II` / `Class III` / `Class IV` / `Class V`） |
| `skill_level` | `int` | 对应数值等级 `2..5` |
| `launch_time_raw` | `str` | 带时区偏移的计划下水时间（ISO-8601） |
| `top_k` | `int` | 期望返回河段数，限制在 `[1, 25]` |
| `preferred_discharge_cms` | `float` | 期望流量（立方米/秒），缺测哨兵回退至 `60.0` |

### 1.2 峡谷河段候选 (`PreparedReachCandidate`)

| 字段 | 类型 | 说明 |
|---|---|---|
| `reach_id` | `str` | 河段编号，保留前导零（如 `"0011"`） |
| `gauge_id` | `str` | 水文站编号，保留前导零（如 `"0101"`） |
| `canonical_grade` | `str` | 归一化急流难度等级 |
| `drop_m_per_km` | `float` | 河道比降（米/公里），区间 `[0.5, 300.0]` |
| `flow_velocity_mps` | `float` | 主流流速（米/秒），区间 `[0.2, 30.0]` |
| `discharge_cms` | `float` | 当前实测流量（立方米/秒），区间 `[1.0, 5000.0]` |
| `water_temp_c` | `float` | 水温（摄氏度），区间 `[-2.0, 40.0]` |
| `eddy_density` | `float` | 回水潭密度（处/公里），区间 `[0.0, 20.0]` |
| `gauge_observed_at` | `str` | 水文站观测时间（UTC 或带偏移 ISO-8601） |
| `travel_lag_minutes` | `int` | 上游水库泄洪波到达本河段的传播滞后分钟数 |
| `spillway_dam_id` | `str` | 河段绑定的上游大坝编号；该大坝存在版本化泄水通告时，通告窗口覆盖河段内嵌窗口 |
| `spillway_windows` | `tuple[dict, ...]` | 上游泄洪时段列表，含 `window_id`、`release_start`、`release_end`、`peak_discharge_cms` |

### 1.3 上游泄水通告 (`SpillwayAdvisory`)

| 字段 | 类型 | 说明 |
|---|---|---|
| `dam_id` | `str` | 发布通告的大坝编号，同坝通告按编号独立排序 |
| `advisory_sequence` | `int` | 大坝侧单调递增的通告版本号；乱序到达的旧通告（序号更小）一律拒绝，不得覆盖新版 |
| `issued_at` | `str` | 通告发布时间（带时区 ISO-8601，归一化至 UTC） |
| `source` | `str` | 通告来源机构标识 |
| `windows` | `list[dict]` | 泄洪窗口列表，字段同 `spillway_windows`，支持强洪峰 `peak_discharge_cms` |
| `allow_same_sequence` | `bool` | 可选，`true` 时允许同序号重发（幂等覆盖），默认同序号也按乱序拒绝 |

通告经 SQLite WAL 持久化（表 `spillway_advisories`，序号在 `BEGIN IMMEDIATE` 事务内校验），跨进程/重启后仍可拒绝旧通告；每次接受新通告立即清空重排缓存并将 `spillway_advisory_epoch` 加一，旧排单结果即刻失效。

### 1.4 动态安全缓冲与安全余量

有效危险区间在原始泄洪窗上叠加洪水波传播滞后与动态缓冲，仍遵循严格半开 `[effective_start, effective_end)`：

```
effective_start = release_start + travel_lag - leading_buffer
effective_end   = release_end   + travel_lag + trailing_buffer
```

- `trailing_buffer = clamp(base + 峰值强度项 + 观测时效项 + 实测上涨项, min, max)`，
  其中观测越旧（gauge age 越大）缓冲越宽，实测流量越接近/超过适航上限缓冲越宽，钳制区间由策略 `spillway_buffer_min_minutes`/`spillway_buffer_max_minutes` 限定。
- `leading_buffer` 仅当洪峰超过强洪峰参考流量（`spillway_strong_peak_cms`）时为正：**强洪峰比小泄水更早封段**；小泄水无前导缓冲，避免误杀临窗可漂河段。
- `apply_travel_lag=False` 时滞后与两类缓冲均归零，退化为原始半开窗判定。
- 决策输出 `safety_margin_minutes` 为下水/航程区间到最近有效危险边的带符号余量：负值表示已侵入风险窗（剔除），非负为距最近封段边的空余分钟，无窗口河段为 `null`（余量无界）；并同时给出 `tightest_window_id` 与实际采用的前/后缓冲分钟数。

## 2. 状态码与决策原因码

- **数据清洗**：`SENTINEL_REPLACED`、`OUT_OF_RANGE_CLAMPED`、`INVALID_SKILL_TIER`、`SKILL_REJECTED`
- **Welford 标准化**：`OK`、`ZERO_VARIANCE_CLAMPED`、`INSUFFICIENT_SAMPLES`、`EMPTY_SAMPLES`
- **安全评分与 OOD**：`IN_DISTRIBUTION`、`OOD_FREE_ENERGY_EXCEEDED`、`OOD_HYDROLOGY_Z_NORM_EXCEEDED`、`MASKED_PADDING_SLOT`
- **泄水窗口**：`NAVIGABLE_CLEAR`、`SPILLWAY_DANGER_WINDOW`、`GAUGE_OBSERVATION_STALE`、`FUTURE_GAUGE_TIMESTAMP`、`MISSING_OR_INVALID_GAUGE_TS`、`INVALID_SPILLWAY_WINDOW`
- **通告版本**：`ADVISORY_APPLIED`；乱序/重复通告拒绝错误码 `stale_spillway_advisory`（HTTP `409`）
- **打散选排**：`DIVERSE_QUOTA_PICK`、`STREAK_RELAXED`、`QUOTA_SPILLOVER`
- **离线评测**：`EVAL_OK`、`EMPTY_PREDICTIONS`、`NO_RELEVANT_GT`、`EMPTY_BOTH`

## 3. HTTP JSON API 清单

| 方法 | 路径 | 用途 |
|---|---|---|
| `GET` | `/healthz` | 返回健康状态、激活策略版本、`config_hash`、`cache_epoch` 与三模块缓存指标 |
| `GET` | `/routes` | 返回全部已注册路由元信息 |
| `GET` | `/api/policy` | 查询当前激活策略、历史版本列表及缓存失效广播记录 |
| `POST` | `/api/policy/publish` | 基于 `expected_version` 乐观锁发布新策略，版本冲突返回 `409` |
| `POST` | `/api/policy/rollback` | 回滚至指定历史策略版本并广播缓存失效 |
| `POST` | `/api/prep/clean` | 清洗划手请求与河段水文输入 |
| `POST` | `/api/norm/welford` | 单趟 Welford 拟合与河段特征标准化 |
| `POST` | `/api/rank/safety` | 计算水文安全 logits、自由能 OOD 拒识与校准概率 |
| `POST` | `/api/rerank/spillway` | 执行泄洪半开窗口剔除、动态安全缓冲与观测时效衰减重排，输出带符号安全余量 |
| `POST` | `/api/spillway/advisory` | 按单调序号接入大坝泄水通告；乱序旧通告返回 `409`，接受后立即级联失效重排缓存 |
| `GET` | `/api/spillway/advisories` | 列出各大坝当前生效通告及重排缓存/乱序拒绝计数 |
| `POST` | `/api/mix/diversity` | 执行 `Decimal` 配额分配与滑动窗口急流打散 |
| `POST` | `/api/rank/dispatch` | 执行完整端到端排单并写入哈希链审计台账 |
| `POST` | `/api/journal/export` | 验证哈希链并以 `os.replace` 原子导出 JSON 台账 |
| `POST` | `/api/eval/run` | 运行批量切片离线评测并返回 `NDCG@K` 与安全统计 |

## 4. CLI 子命令

- `python3 -m kayak_river_rank.cli demo`：端到端标准场景演示。
- `python3 -m kayak_river_rank.cli degraded`：脏数据哨兵、极端水情 OOD、零方差保护、并发版本冲突与空评测切片验证。
- `python3 -m kayak_river_rank.cli serve --host 0.0.0.0 --port 8000`：启动 HTTP JSON 服务。
- `python3 -m kayak_river_rank.cli rank <request.json>`：读取请求文件执行排单。
- `python3 -m kayak_river_rank.cli eval <slices.json>`：执行离线切片评测。
- `python3 -m kayak_river_rank.cli export <output.json>`：原子导出审计台账。
- `python3 -m kayak_river_rank.cli advisory <advisory.json>`：接入版本化泄水通告（支持单对象或 `{"advisories": [...]}` 批量）；乱序旧通告以退出码 `1` 拒绝。
