# FT-1 盲评服务与离线分析

本目录独立于 VisualOcean Python 安装包。以下命令从仓库根目录执行。

## 新一轮盲评

原始题库的分组和正确答案曾进入 Git 历史。归档仅用于回顾已有研究。新一轮盲评应使用新的作品、空的题库目录和独立的数据库，并将每轮的原始数据和映射分别保存在受控位置。

1. 将 `FT1_RUN_ROOT` 设为包含 `_meta/phase2_main_summary.json` 和 `_meta/phase3_verify.json` 的实验目录。将 `DATA_DIR` 设为仓库外本轮专用的空目录。
2. 运行 `python experiments/ft1/build_blind_trials.py`。每次生成都会重新分配题目、选项和图片标识，并覆盖该目录中的同名文件。请保留本轮私有的 `trials_key.json` 供分析使用。公开仓库不再跟踪该文件。
3. 运行 `python experiments/ft1/blind_review/package_deploy.py`。可用 `FT1_DEPLOY_TAR` 指定输出文件，默认在脚本旁生成 `ft1-deploy-v3.tar.gz`。部署包包含服务脚本、公开题库、实际引用的图片和缩略图。
4. 解包后，从解包目录运行 `python server.py --images-dir images --thumbs-dir thumbs`。服务端 `DATA_DIR` 应指向解包后的公开 `data`，默认即为该目录。把 `DB_PATH` 指向仓库外本轮独立的 SQLite 文件。可用含时区的 `CUTOFF_ISO` 设置截止时间。

### 管理与隐私

默认仅监听回环地址。原始结果导出默认关闭。需要导出时，设置 `FT1_ADMIN_TOKEN_FILE` 或 `FT1_ADMIN_TOKEN` 为新生成的随机令牌。通过受保护的连接在 HTTP 请求头中发送 `Authorization: Bearer <令牌>`，请求路径为 `/admin/export`，配置前缀的服务需加上相应前缀。服务拒绝带查询参数的导出请求。请轮换曾出现在 URL 或旧配置中的令牌。

IP 计数默认使用进程启动时生成的独立随机盐。若要跨重启保持计数，请单独配置 `FT1_IP_SALT_FILE` 或 `FT1_IP_SALT`。原始导出、评审数据库和 SQLite 旁文件均可能包含评审数据，应私下保存。

## 统计与验证

在分析机器上，将 `DATA_DIR` 设为匹配本轮的私有题库目录。运行 `python experiments/ft1/analysis/analyze_ft1.py --db <数据库文件> --out-dir <本轮输出目录>`。选择新的输出目录可保留归档报告。默认主分析要求至少一条正式答案，且本轮注意力检测全部通过。旧版 P1–P6 各有两道检测题，v3 每轮一道。未通过检测的非空答卷仅进入未过滤的敏感性分析。置换检验对同题各次结果同时翻转符号，假设判定使用未四舍五入的 Wilcoxon p 值。归档统计没有按新规则回算。

运行器的 `--only r001` 会单独输出 `phase2_main_r001_summary.json` 和 `phase2_main_r001_progress.json`。全量文件仍由全量汇总生成。

离线回归测试仅使用临时题库、合成问卷、回环地址 HTTP 和模拟浏览器响应。Python 测试需要 Pillow，Node 测试使用内置测试工具。

```sh
python -B experiments/ft1/test_blind_review_e2e.py
node --test experiments/ft1/review.test.mjs
```
