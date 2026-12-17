# 任务完成后通知 master

这是一个可选的[本地扩展](../../docs/extensions.md)。构建任务、定时报告或服务检查将结果放入文件队列，LysBot 私聊通知 `MASTER_QQ`。通知直接调用 `notify_master`，不消耗模型额度。

## 安装

把本目录复制到**实际挂载的** `extensions/queued_notifications/`，然后重启 Bot。以下命令适用于默认挂载且目标尚不存在的情况。已有插件请保留定制代码。

```powershell
# Windows PowerShell，在 LysBot 根目录
Copy-Item -Recurse examples/queued_notifications extensions/queued_notifications
docker compose restart bot
```

```bash
# Linux / macOS，在 LysBot 根目录
cp -R examples/queued_notifications extensions/queued_notifications
docker compose restart bot
```

生产部署使用独立插件目录时，先按 Compose 挂载找到实际目录。插件随 `extensions/` 挂载加载，无需重新构建镜像。请确认日志显示 `queued_notifications` 加载成功。

双账号可以同时在线。插件每轮通过 `get_service_bot()` 选择当前值班号。没有唯一可用的值班号时，这一轮不认领任务。下一轮会重新获取账号，任务有效期照常计算。两个账号都需要能私聊管理员。

## 提交一条通知

安装后可以直接使用容器内的 Python，不要求宿主机安装依赖。下面的命令会将一条真实私聊通知加入队列。

```bash
docker compose exec bot python /app/extensions/queued_notifications/enqueue.py --directory /app/data/queued_notifications --id build-demo-001 --text "示例项目构建完成，测试通过。" --ttl 3600
```

外部程序也可直接调用同一个脚本，只需 Python 3.11+ 标准库，不需要 API key 或 QQ 号：

```bash
python examples/queued_notifications/enqueue.py --directory data/queued_notifications --id report-demo-001 --text "每日报告已生成。" --ttl 3600
```

外部程序必须能访问 bot 使用的同一队列目录。默认 Compose 的 `/app/data/queued_notifications` 对应宿主机 `data/queued_notifications`；自定义挂载时替换 `--directory`。远程 CI 需要共享目录或在部署机器执行提交命令。

`--id` 使用稳定的任务编号，例如构建 ID 或报告日期；生产者重试时复用它。每条新通知使用新 ID。去掉首尾空白后 ID 长度为 1 到 200 个字符。同一 ID 重复提交相同内容会提示 `already_queued`，不同内容会报错。已有回执时返回 `already_attempted`。`--ttl` 是有效秒数，默认一小时；每条文本最多 1800 字符。

## 队列与回执

队列在 `LLM_CHAT_DATA_DIR/queued_notifications/` 下，每 10 秒检查一次，每轮最多处理 20 项，单项等待发送结果最多 20 秒。

```text
queued_notifications/
├── pending/     # 任务文件，已处理的任务也可能保留在这里
└── receipts/    # 持久化发送状态，也是防重复依据
```

- `sent` 表示 QQ 返回了 `message_id`，不代表对方已读。
- `expired` 和 `rejected` 分别表示任务已过期或格式不合法，均未发送。
- `sending` 和 `unknown` 表示已认领但结果未确认，可能发送过，也可能没有发送。插件不会自动重发。

两个目录均以任务 ID 的 SHA-256 加 `.json` 为文件名。判断是否处理过时查 `receipts/`，仅看 `pending/` 的文件数量无法得知积压量。这是**每个 ID 至多尝试一次**的示例，不保证每条通知必达。进程退出、超时、断网或回执写入失败时，宁可保留待核对状态。不要自动删除回执重试；确认确实需要补发后再用新任务 ID 提交。备份或迁移时一起保留任务与回执。

任务先写临时文件，再通过同目录硬链接原子发布；使用支持硬链接的本地文件系统（如 NTFS、ext4）。收件人始终由 LysBot 的 `MASTER_QQ` 决定，任务不能指定其他收件人。只给可信的本地程序写队列权限，不把它当作公开网络接口。
