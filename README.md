# LLM Training Skills

维护可复用的模型训练、推理及数值一致性诊断 skill，将实际实验中的方法和经验沉淀为可执行流程。

本仓库为私有仓库。所有者：Seren-hao；维护邮箱：3044484653@qq.com。

## Skill 目录

| Skill | 用途 | 入口 |
| --- | --- | --- |
| train-rollout-alignment | 跨模型、框架和设备的训推一致性诊断流程，按项目能力选择适用检查项 | [SKILL.md](skills/train-rollout-alignment/SKILL.md) |
| rl-preflight | 多机 RL 启动前分层巡检，发现阻塞提前返回，覆盖设备、通信、内存与启动配置 | [SKILL.md](skills/rl-preflight/SKILL.md) |

```text
skills/
├── rl-preflight/
│   ├── SKILL.md
│   └── snapshot.sh
└── train-rollout-alignment/
    ├── SKILL.md
    └── references/
        └── applicability.md

evaluations/
├── glm-loop-20261205.md       # 独立项目评估，不是 skill 的依赖
├── runtime-20261205.md        # 初轮隔离运行、正负控制与工具自身校验
└── skill-execution-23-20261205.md # 按八步流程实际执行的可用性评估
```

## 训推一致性标准流程

1. **基线验证**：闭环运行与统计问题，保存 Pearson、rollout probs 和 logprob 指标。
2. **权重同步**：检查导出、格式转换、传输、推理加载和实际生效，有问题则修复。
3. **权重更新**：检查梯度、优化器、参数变化及冻结参数，有问题则修复。
4. **路由重放**：开启支持的重放模式，核对实际消费的专家编号，完成功能验证。
5. **逐算子、逐模块、逐层对照**：同输入独立对照与连续前向对照相结合。
6. **结合后端的切分对照与控制实验**：先区分存储分片与计算分片，再选择可比较的局部或完整张量边界，逐因素归因。
7. **精度与性能评估**：比较前向、反向、耗时及显存，决定保留或回退。
8. **端到端复测**：至少覆盖两个优化步骤，验证更新后的权重参与后续 rollout。

完整要求以 SKILL.md 为准。功能跑通、数值达标、训练质量提升分别给出证据；历史误差值不作为通用验收阈值。

主 skill 不绑定模型系列、训练/推理框架、硬件或重放模式。先识别项目能力，再生成算子与切分对照表。无路由的模型将重放标记不适用；需要重放但后端不支持时标记能力缺失。单设备不要求分布式检查，共享参数实例不虚构同步链路。区分只读评估、隔离运行评估和修复复测；“不改代码”不等于“不能运行已授权的测试”。

通用检查表：[跨模型与后端适用性](skills/train-rollout-alignment/references/applicability.md)。

独立项目案例：[GLM Loop 只读评估](evaluations/glm-loop-20261205.md)，仅作为一次验证材料，不决定其他项目使用哪些算子、框架或配置。

运行评估：[隔离实验与流程改进](evaluations/runtime-20261205.md)。区分真实闭环、组件测试及合成控制的证据范围。

完整流程评估：[23 节点八步执行记录](evaluations/skill-execution-23-20261205.md)。包含实际逐层对照、同步与路由审计、诊断工具问题及通用 skill 改进；明确“流程可执行”与“模型数值已达标”的区别。

## 如何复用

### 获取仓库

使用有权限的 GitHub 账号：

```bash
gh repo clone Seren-hao/llm-training-skills
```

### 直接使用

在支持读取本地文件的编码助手中，指定克隆后的绝对路径：

```text
读取 <仓库绝对路径>/skills/train-rollout-alignment/SKILL.md，
按八步流程诊断当前项目的训推一致性。

模型/权重：<路径>
训练/推理/调度框架：<框架与版本>
可用机器和卡：<资源>
启动脚本与数据集：<路径>
本次范围：<诊断 / 修复并复测>
```

也可以只要求其中一个环节，例如：“按该 skill 的第 2 步诊断权重同步，暂不修改代码。”

### 放入本地技能目录

对于使用 `$CODEX_HOME/skills`（未设置时通常为 `~/.codex/skills`）的环境，将整个 `skills/train-rollout-alignment` 文件夹复制到该目录。已有同名 skill 时先检查本地修改，避免直接覆盖。

被客户端发现后，可以用 `$train-rollout-alignment` 调用。客户端若未识别新技能，先使用上面的绝对路径方式。

仓库是维护源；复制安装的版本不会自动随 `git pull` 更新，需要同步对应文件夹。不要把本机路径、机器凭据、访问令牌或模型权重放入 skill。

## 持续完善

- 通用流程维护在 `SKILL.md`；`references/` 放通用方法，具体项目评估放在仓库 `evaluations/`，不让 skill 依赖案例模型。只有有实际收益时才增加经过验证的 `scripts/`。
- 用 Issue 记录可复现问题、环境、预期/实际结果和脱敏证据。
- 每次改进说明修改原因、适用范围、验证结果及限制；建议通过分支和 PR 审阅。
- 保持八步主流程；局部修复影响前置结论时重新验证，不只补文字。
- 新增脚本需要实际运行验证。格式校验通过不等于真实任务验证通过。
- 涉及算子替换的经验同时记录精度和性能；未经验证的推测不能写成固定规则。

提交示例：

```bash
git checkout -b improve/replay-validation
# 修改 skill，并完成相关验证
git add skills/train-rollout-alignment/SKILL.md
git commit -m "docs: clarify routing replay validation"
git push -u origin improve/replay-validation
```

如本机已有 skill-creator，可使用其校验器：

```text
python -X utf8 <skill-creator路径>/scripts/quick_validate.py skills/train-rollout-alignment
```

当前版本保持八步流程，按实际模型和后端能力选择检查项。已进行文件格式校验及跨场景规则走查；真实项目证据目前限于独立案例记录，不代表所有模型和后端都已实测。
