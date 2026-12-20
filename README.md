# 中文新闻分类中的软标签替换与知识蒸馏

机器学习期末报告的实验附件。选读 [Song 等，ACM MM 2023](https://doi.org/10.1145/3581783.3612162)。在 THUCNews 六频道上部分复现原文第 4.1 节和第 5.1 节。图像模型和完整 EffDstl 训练未复跑。

**[下载实验附件 thucnews-kd.zip](./thucnews-kd.zip)**　·　[Agent 对话](./AGENT_DIALOGUE.md)　·　[项目工作流](./WORKFLOW.md)　·　[复核技能](./SKILL.md)　·　[复算脚本](./verify.py)

压缩包包含以上文档、全部实验代码、数据与模型校验信息、实验协议、逐篇预测及结果。解压后进入含有 `verify.py` 的目录。只需 Python 和 NumPy，复算时无须联网、下载语料或训练模型。

```bash
python -m pip install numpy
python -X utf8 verify.py
```

## 纸质报告与文件对照

| 位置 | 问题 | 实验代码和结果 |
|---|---|---|
| 表 1、2 | 原论文与三种替换 | [原文](https://cse.buffalo.edu/~jsyuan/papers/2023/mmfp2061-song.pdf)表 1、图 3 至图 5 |
| 表 3 | 数据清洗与组级划分 | `src/data`、`src/results/prepare.py`、`evidence/clean.json`、`split.json` |
| 表 4 至 8 | 强弱教师、动态替换及余量分配 | `src/论文复现/run_song.py`、`evidence/song.json` |
| 表 9、10 | 样本量与五折加权 | `src/results/train.py`、`src/折外加权实验`、`evidence/oof.json` |
| 表 11 至 17、图 1 和 2 | 见过与留出、选轮、频道变化 | `软标签来源研究` 及子目录、`evidence/components.json`、`epochs.json` |
| 表 18 至 20 | 隐藏频道训练和限额复核 | `src/论文复现/新闻分拣`、`evidence/sorting.json` |

## 三个关键对照

- 3,000 篇均衡测试新闻上，换用强教师后，学生准确率平均提高 0.433 个百分点。改变动态替换时剩余 1% 的分法，三次训练合计只多答对一次。
- 12,000 篇另抽的新闻上，同为 940 次参数更新，完整软标签组比重复组高 1.739 个百分点，95% 配对区间为 1.422 至 2.053。
- 每 100 篇挑 20 篇交给教师复核，平均准确率从 89.383% 增至 89.969%。全量教师为 90.022%。这是用存档预测进行的离线模拟，没有测量线上时间或能耗。

原始新闻和模型权重不随包分发。数据来源、校验方法、训练顺序和环境限制见工作流。为保护个人信息，带姓名和学号的报告只用于纸质提交。
