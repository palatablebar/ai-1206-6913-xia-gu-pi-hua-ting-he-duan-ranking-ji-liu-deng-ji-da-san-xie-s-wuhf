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
| `spillway_windows` | `tuple[dict, ...]` | 上游泄洪时段列表，含 `window_id`、`release_start`、`release_end`、`peak_discharge_cms` |

## 2. 状态码与决策原因码

- **数据清洗**：`SENTINEL_REPLACED`、`OUT_OF_RANGE_CLAMPED`、`INVALID_SKILL_TIER`、`SKILL_REJECTED`
- **Welford 标准化**：`OK`、`ZERO_VARIANCE_CLAMPED`、`INSUFFICIENT_SAMPLES`、`EMPTY_SAMPLES`
- **安全评分与 OOD**：`IN_DISTRIBUTION`、`OOD_FREE_ENERGY_EXCEEDED`、`OOD_HYDROLOGY_Z_NORM_EXCEEDED`、`MASKED_PADDING_SLOT`
- **泄水窗口**：`NAVIGABLE_CLEAR`、`SPILLWAY_DANGER_WINDOW`、`GAUGE_OBSERVATION_STALE`、`FUTURE_GAUGE_TIMESTAMP`、`MISSING_OR_INVALID_GAUGE_TS`、`INVALID_SPILLWAY_WINDOW`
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
| `POST` | `/api/rerank/spillway` | 执行泄洪半开窗口剔除与观测时效衰减重排 |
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
