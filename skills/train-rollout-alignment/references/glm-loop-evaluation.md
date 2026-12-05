# GLM Loop 项目对 skill 的只读评估

评估日期：2026-12-05。目标项目：用户指定的 `glm_54_verl` 共享目录。用途是完善 skill，不修复模型代码，不启动训练，不修改配置或权重。

## 证据与范围

本次通过可连接节点只读核查当前源码及启动配置，结合本地留存的该项目历史运行产物进行桌面走查。没有运行新的精度、性能或端到端实验，也没有做独立代理盲测。因此本次验证的是 skill 的适用性、判断边界与证据要求，不是模型当前数值一致性的验收。

当前读取的版本：

| 仓库 | HEAD | 工作区状态 |
| --- | --- | --- |
| FSDPTurbo | ac793c8 | 读取时无 Git 修改 |
| verl | a4bccf57 | 已有 transformer_impl.py 修改、LoRA 示例与测试未跟踪；本次没有修改这些内容 |
| sglang | 04eda98ad9 | 读取时无 Git 修改 |

关键来源均为项目根目录的相对路径：

- `FSDPTurbo/fsdp_turbo/models/glm/glm_loop/modeling_glm_loop.py`
- `sglang/python/sglang/srt/models/glm_loop.py`，继续继承 `glm5_next.py` 中的实现。
- `verl/examples/ascend_extras/glm_loop_lora/run_rl_geo3k.sh`
- `verl/verl/workers/engine/fsdp/transformer_impl.py`
- 历史产物：本地留存的 `lora_work/rl_validation.json`、`lora_work/adapter_reload.json`，对应项目的 Geo3K LoRA 两步运行。历史报告不能替代当前 trace。

内容摘要（SHA-256），便于以后判断案例是否过期：

| 文件 | SHA-256 |
| --- | --- |
| 训练 modeling_glm_loop.py | 4ce6dd5777bb848d5e7f9a39c82b7150fc38afdeb11c7e2a8aea63745f3f9a40 |
| transformer_impl.py | 73befbd5bc1baf497859d0bcd8664be2593ba62f111af283329124e53efa6258 |
| 推理 glm_loop.py | c6f9817c981c810eef11cd6fd224175687849675c163d01b788cab82a3d415a6 |

## 用项目结构检验算子清单

| 实际结构或条件 | 原 skill 的不足 | 更新后的正确行为 |
| --- | --- | --- |
| `GlmLoopAttention` 包含 q_a/q_b、kv_a/kv_b 和 RoPE | 固定 Q/K/V 清单粒度不足 | 根据 MLA 相关投影和真实语义边界建立映射，不能只找同名 Linear |
| `runs_indexer` 取决于前缀是否存在和该层是否有 Indexer | 容易要求每层每轮都采集 Indexer | 按激活条件列清单，区分首次执行与复用 top-k 的循环执行 |
| Indexer 辅助 loss 需要训练模式、梯度开启及 coefficient > 0；启动示例 coefficient=0 | 容易误判没有 Indexer 辅助梯度为故障 | 把当前禁用分支标记不适用，不能凭零梯度修改模型 |
| `loop_damp_gates`、共享层、循环前缀 KV 和有效层 slot | 通用层号可能覆盖重复调用，遗漏模型特有算子 | 加入循环边界和 damp gate 候选，使用物理层/轮次/执行层标识，追踪继承的 forward |
| Experts 可走 eager、fused 以及父类 dispatch | 仅凭模型类名无法知道真实 GMM 路径 | 同时检查配置、注册和实际运行 trace；静态候选不算已运行 |
| 训练端 `selected_attention` 使用 registry 分发 | 将配置 eager 等同于所有底层算子 eager 会出错 | 区分框架 attention 配置与具体算子的后端选择 |
| 推理 `GlmLoopDecoderLayer` 继承 `Glm5NextDecoderLayer` | 只读一个模型文件会遗漏实际核心路径 | 沿父类、后端分支继续追踪；未获取 trace 不宣称某个融合内核已运行 |
| 视觉塔与 Attention LoRA | 固定要求视觉梯度会把冻结策略误判为故障 | 图像前向与可训练参数审计分开，冻结视觉参数不要求更新 |

## 用实际后端检验切分方法

启动示例明确包含：训练 `fully_shard_parallel_size=8`；推理 `tensor_model_parallel_size=8`，Attention 后端 `ascend`。

这不是“两端相同的 TP8”。FSDP 描述参数存储/收集生命周期；TP 描述前向计算切分。对照需检查前向时真正物化的权重和激活布局。

| 比较对象 | 合理方式 | 不能采用的方式 |
| --- | --- | --- |
| TP 分头/列切分输出 | 按全局 head/feature 坐标拼接后与训练端相同逻辑张量比较 | 相同 rank 编号直接配对 |
| O 投影的局部部分和 | 局部 GEMM 与 collective 后结果分别取证；完整结果与训练输出比较 | 将各 rank 部分和沿 feature 维直接拼接 |
| 专家输出 | 按专家 ID、token、top-k 槽位及调度顺序还原 | 把 EP 的 rank 顺序当专家顺序 |
| 多模态/循环位置 | 保留 token 位置、图像位置和有效执行层映射 | 将物理层索引当每次执行唯一标识 |

本次没有采集新张量，也没有把训练生产配置改成 TP8。需要匹配切分以定位舍入时，应另做隔离控制用例。

## 八步流程桌面走查

| 步骤 | 可用证据与发现 | 本次评估结论 |
| --- | --- | --- |
| 1 基线 | 历史两步报告含 Pearson 与概率差异 | 能读取基线；逐 token 原始值、当前运行及分位数仍需补证，不能标本次复测通过 |
| 2 同步 | 当前 merged LoRA rollout 路径调用 `unfuse_moe_params`，HF 保存出口单独保留合并参数 | Skill 能要求分别验证两个格式出口；未重新执行实际加载验证 |
| 3 更新 | 历史 adapter 梯度有限、参数抽样变化，冻结参数抽样无变化 | 证据支持历史功能更新，不支持全量冻结审计；报告奖励/优势为零，不能宣称策略学习改善 |
| 4 重放 | 示例开启 R3；Router 存在全零 ID 行回退，Decoder 按 loop_cache_idx 消费；最外层 forward 在传入 replay 时检查 shape、有效位置缺失、ID 越界及重复，排除最后未消费输入位置 | 上游已有保护，不能把局部回退直接报为 bug；实际调用是否携带 replay 及逐 token 一致性仍需运行证据 |
| 5 逐点对照 | 当前模型包含条件 Indexer、MLA、循环状态、damp gates、视觉与 LoRA | 固定算子清单不足，已改为实际模型映射 |
| 6 切分归因 | FSDP8 对 TP8 | 原“相同切分”表述易误用，已改为先识别后端语义再选择局部/完整边界 |
| 7 精度性能 | 本次未替换算子，未运行 benchmark | 标记本次未执行；不编造精度或性能收益 |
| 8 端到端 | 历史两步闭环和 adapter 重载报告 | 本次仅复核历史证据；不能宣称当前源码端到端已复测 |

历史数值举例（不是本次实测）：

| 指标 | Step 1 | Step 2 |
| --- | --- | --- |
| 概率 Pearson | 0.9993194938 | 0.9944665432 |
| 概率差异均值（历史报告字段） | 1.1911267e-5 | 2.0370026e-5 |
| logprob 差异均值（历史报告字段） | 0.0188867170 | 0.0667034537 |

Step 2 差异增大值得复核，但两个步骤样本不一定相同。不能从这张表直接判断同步失败、LoRA 合并错误或 BF16 舍入是唯一原因。需要固定诊断 batch/token/路由，分别比较更新前后和同步前后的语义边界。

## 验证 skill 改进是否有效

本次采用对实际源码和已有产物的规则走查，检查更新后的 skill 是否导出以下决策：

1. 只读评估请求：只更新 skill 和案例，模型/框架源码及启动配置无改动。
2. FSDP8 对 TP8：生成逻辑张量映射，不建议直接修改生产拓扑。
3. Indexer loss coefficient=0：不把禁用辅助梯度当训练故障。
4. 重放零 ID 行：检查入口保护、有效域与 sentinel，不一概报错或放行。追踪最外层后确实发现有效位置已有缺失/越界/重复保护，这是本次走查避免误报的具体案例。
5. 历史高 Pearson：报告功能、数值和质量三个不同结论，保留第二步异常线索。
6. 无新 benchmark：明确精度性能待验证，不声称实测收益。

以上决策已写入主 skill。格式与链接检查仅验证文件可用性；后续实际运行或独立行为评估仍可暴露新的遗漏。
