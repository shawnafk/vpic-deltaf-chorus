# 计算算例

这里集中存放 15 套完整输入。每个文件名去掉 `.json` 就是 `--case` 的名称。[run.py](run.py) 自动选择可执行文件、生成初态并记录运行参数。以下命令都从仓库根目录执行。

```bash
python3 examples/run.py --list
python3 examples/run.py --case open-smoke --dry-run
python3 examples/run.py --case open-smoke --threads 4 --out runs/open-test
python3 tools/read_run.py runs/open-test
```

## 固定粒子槽位 · `vpic-df`

| 输入 | 格数 | 每格标记 | 步数 | 主要诊断 |
|---|---:|---:|---:|---|
| [smoke](fixed/smoke.json) | 256 | 256 | 200 | 逐步场与电流，第 0、100、200 步的粒子快照 |
| [zero](fixed/zero.json) | 256 | 256 | 2,500 | 镜场、粒子反射、零响应 |
| [cold](fixed/cold.json) | 256 | 16 | 5,000 | 冷流体离散色散，热标记不反馈电流 |
| [linear](fixed/linear.json) | 256 | 256 | 15,000 | 正向 m=7 单模频率与增长率 |
| [linear-hi](fixed/linear-hi.json) | 256 | 2,048 | 15,000 | 增加采样数后的线性结果 |
| [nonlinear](fixed/nonlinear.json) | 256 | 256 | 14,000 | 较强种子，粒子快照与抽样轨迹 |

## 开放端与正波数投影 · `vpic-chorus`

[open-smoke](open/open-smoke.json) 和 `match` 的三个边界开关相同。它保留 6,528 格，将每格初始标记数降至 32，只运行 200 步。下列正式组均为每格 2,048 个初始标记、65,000 步。左、右两端都吸收出射粒子。

| 第一组种子 | 第二组种子 | 平衡电子入口 | 右侧热电流衰减 | 左端持续弱波 |
|---|---|---|---|---|
| [right](open/right.json) | [right2](open/right2.json) | 右 | 关 | 关 |
| [steady](open/steady.json) | [steady2](open/steady2.json) | 两端 | 关 | 关 |
| [mask](open/mask.json) | [mask2](open/mask2.json) | 两端 | 开 | 关 |
| [match](open/match.json) | [match2](open/match2.json) | 两端 | 开 | 开 |

从上到下逐项改变边界条件。若要保持粒子池预留比例也相同，用 `right2` 对照 `steady2`。见 [边界条件](../docs/BOUNDARIES.md)。

## 用局部配置做对照

[configs/](configs/) 里的三个 JSON 只包含需要改动的参数，搭配下方基准使用。可将同一命令中的 `--dry-run` 换成 `--out runs/新名称` 正式运行。

```bash
python3 examples/run.py --case linear --config examples/configs/linear-short.json --dry-run
python3 examples/run.py --case linear --config examples/configs/mirror-packet.json --dry-run
python3 examples/run.py --case open-smoke --config examples/configs/no-incoming.json --dry-run
```

- [linear-short](configs/linear-short.json) 只计算 500 步，适合检查输出间隔。时长不足以用默认窗口拟合增长率。
- [mirror-packet](configs/mirror-packet.json) 在反射粒子、吸收波场的镜场中初始化高斯包络波。极化采用均匀冷模近似，初期可能调整。
- [no-incoming](configs/no-incoming.json) 只关掉左端持续弱波，初始弱波仍在。与 `open-smoke` 配对可检验入射开关。

要增加可用 `--case` 选择的算例，在同组目录复制一份完整 JSON 并取唯一文件名。`--list` 会自动发现它。个人参数扫描也可把覆盖文件放在仓库之外，通过 `--config` 传入。请参阅 [参数字典](../docs/CONFIG.md)、[详细教程](../docs/EXAMPLES.md) 和 [验算方法](../docs/VALIDATION.md)。
