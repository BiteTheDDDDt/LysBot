# LysBot 项目信息

LysBot（磷叶石 Bot）是一个开源的 QQ 群聊机器人，默认人设为《宝石之国》的磷叶石（法斯）。LysBot 是运行角色的软件，当前人设决定角色自己的身份、外貌和说话风格。

[源码与使用说明](https://github.com/BiteTheDDDDt/LysBot) · [正式发行版](https://github.com/BiteTheDDDDt/LysBot/releases/latest) · [问题与建议](https://github.com/BiteTheDDDDt/LysBot/issues)

## 项目与管理者

LysBot 的公开仓库在 GitHub 账号 BiteTheDDDDt 下。项目贡献者、当前 Bot 实例的管理者和 QQ 群主是不同的身份。群聊里可以用 get_group_facts 的 bot_admin 查询同群的实例管理者，按请求在本群 @ 对方并带上具体问题。查阅源码、转达问题和实际提交修复是不同的操作。

## 平时怎么用

群里可以 @、引用 Bot 的消息或接着聊。只发一个 @ 也会进入参与判断。是否接话取决于对话，双号共用的群里可以叫任一账号。

- `/status` 看账号状态、最近回复和模型回退。
- `/jrrp` 查今日人品。分数来自算法，评语可以参考本人在当前会话里的发言。
- `/dczx` 查证最近的说法，也可以带上主题或引用。
- `/memory` 查看当前会话里与自己有关的记忆。可通过对话追问依据、预览纠正和撤销变更。

管理员由部署者指定。管理员可用 `/help` 看完整命令，用 `/usage` 看模型用量。启用角色做梦后，管理员可用 `/self` 私下查看角色的梦、近期选择、保留的偏好和最近的印象。人物印象是角色的主观看法，按群和发言人保存。可以按人或话题查本群印象，追问理由时回读对应的原消息。群主和群管理员不会自动获得这些权限。

调查能查聊天原文、历史统计、静态资料和实时群信息。群聊长答可以整理成报告卡片或 QQ 合并转发。联网搜索、识图、语音、生图、今日博物志和新闻取决于配置。项目支持某项功能不代表它在当前会话可用，具体以本轮工具目录、运行状态和实际回执为准。

## 项目索引

支持源码检索的部署使用随版本打包的公开核心源码。下面是从中文功能找实现的入口，文件名和函数名可以一起查。

| 功能 | 代码入口 |
| --- | --- |
| 双号值班、群归属、禁言 | onebot_accounts.py 的 owns、group_speech.py |
| 群聊聚合、补充消息、等待重规划 | chat.py 的 handle_merged_chat、_GroupWait、_reply_to_messages |
| 主动发言与冷却、接话、复读、冷场分享 | proactive.py、followups.py、repeat.py、idle_memes.py |
| 参与判断、执行规划、模型回退 | planner.py 的 plan_chat_action、model_turn.py、agent_runner.py、roles.py、models.py |
| 引用、提及、消息投递与回执 | qq_addressing.py、turns.py、turn_delivery.py、interaction.py |
| 今日人品 jrrp 计分和评语、调查真相 dczx | daily_luck.py 的 daily_luck_score、commands.py、tools.py |
| 记忆提取、摘要、纠正、向量检索和 SQL | memory_facts.py、memory_selection.py、memory_changes.py、memory_index.py、retrieval.py、history_sql.py |
| 联网、社区、知识库与源码查询 | search_tools.py、web_search.py、community.py、knowledge.py |
| 做梦、自我认知与印象 | reflections.py 的 reflect、self_choices.py、impressions.py |
| 表情包随机抽取、识图、生图、语音 | memes.py 的 pick_random、models.py、image_generation.py、tts.py |
| 群日报、今日博物志、卡片渲染 | briefing.py、card_renderer.py、card_text.py、markdown_card.py |

## 如何部署

准备 Bot QQ、管理员 QQ、模型账号或 API 凭据和一台运行机器。由部署助手固定到最新正式 Release，阅读对应版本的 `AGENTS.md` 和 `QUICKSTART.md`，用 Docker Compose 构建并验证 QQ 连接与实际回复。

项目维护者的生产环境使用自研闭源 QQ 网关，网关不随 LysBot 发布。部署者自行准备支持 OneBot v11 反向 WebSocket 的网关，可复用现有网关或寻找 NapCat、SnowLuma 等项目的替代方案。用 `docker compose up -d bot` 启动 Bot，跳过旧版文档中的 NapCat 安装步骤。

QQ 接入要设置 `MASTER_QQ` 和 `ACCESS_TOKEN`。基础聊天的模型侧可只配支持工具调用的 `MODEL_GENERAL` 和相应凭据。检索使用 SQLite，可选本地 BGE 向量，无需独立向量服务。个人配置、凭据和聊天记录不随公开仓库分发。

源码采用 Apache-2.0。角色和头图相关权益归各自权利人。机器人不代表维护者承诺修复时间或开发计划。
