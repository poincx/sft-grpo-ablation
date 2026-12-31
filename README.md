# sft-grpo-ablation

本项目研究 SFT 与 GRPO 的四组 2×2 消融实验：单独 SFT、单独 GRPO、SFT 后接 GRPO，以及两者的交互效应。实验协议、数据划分规则和评估标准见 [`docs/protocol.md`](docs/protocol.md)。

## 复现数据

数据配置固定在 [`configs/data.yaml`](configs/data.yaml)，包含各数据集和 tokenizer 的 Hub revision、SFT 过滤规则及 leakage 检查配置。安装依赖后运行：

```bash
uv sync
uv run python scripts/prepare_data.py
```

脚本会准备 `sft_train`、`gsm8k_dev`、`gsm8k_grpo_train` 和三个测试集，写出被 git 忽略的 `data/prepared/*.jsonl`，以及需要提交的 `manifests/`（包括 `data_manifest.json`、各 split 的 metadata/ID 文件和 `leakage_report.json`）。

运行测试：

```bash
uv run pytest -q
```

## 当前进度

- 协议已更新到 v1.2，固定了数据源、过滤规则、leakage 检查和实验设计。
- 数据准备流程已实现并通过单元测试；已用固定 revision 的数据生成 `manifests/`：`sft_train` 为 8,990 条（采样 9,000 条后移除了 10 条与 `gsm8k_dev` 重叠的记录）。
- 泄漏检查已覆盖训练集对三个测试集、`sft_train` 对 `gsm8k_dev`，以及 `gsm8k_dev` 对三个测试集的只读审计；当前 `gsm8k_dev` 对测试集匹配 0 条，结果记录在 `manifests/leakage_report.json` 的 `audit_sets` 中。
- `configs/templates/chatml.jinja` 已加入 `{% generation %}` 标记，仅覆盖 assistant 回复内容及终止 `<|endoftext|>`；渲染文本不变，模板 SHA-256 记录在 `manifests/data_manifest.json`。
- 已检查 `sft_train`、`gsm8k_dev`、`gsm8k_grpo_train` 的模型可见文本字段是否包含固定 tokenizer 的全部 special/added tokens（含 `<|im_start|>`、`<|im_end|>`、`<|endoftext|>`、`<think>`、`<tool_call>` 等）：0 条命中；准备脚本在泄漏清除后、写出数据前执行该项检查，并对 SFT 消息键与角色做白名单校验，命中或 schema 异常都会直接报错。
- 尚未开始模型训练、调参或测试集评估。
