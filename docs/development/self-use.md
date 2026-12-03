# 鸣潮拾穗：自用版本

这是基于 OK-WW 和 ok-script 的个人分支，保留开源许可和原作者署名。
本次改名保留在个人 fork 中。

## 本机启动

使用桌面或开始菜单的“鸣潮拾穗”快捷方式。它指向本仓库的
`native/shisui-runtime.exe`，工作目录为本仓库根目录。

该 EXE 在同一进程内加载 Python 3.12 DLL，再运行 `main.py`。
任务管理器中的长期主进程为 `shisui-runtime.exe`，产品名称为“鸣潮拾穗”，
任务栏 AppUserModelID 为 `Shisui.Desktop`。解释器不会另起 Python 子进程。
浏览器和模型服务等组件仍可启动正常的辅助进程。

源码运行需要本仓库已安装依赖的 `.venv`。也可通过环境变量
`SHISUI_PYTHON_EXE` 指定 Python 3.12；无效值会停止启动。
安装器运行时，入口使用 PyAppify 指定的 app.json 同目录中的 `python`。

重新构建和验证入口：

```powershell
./native/Build-ShisuiRuntime.ps1
./native/Test-ShisuiRuntime.ps1
```

`native/ShisuiRuntime.cs` 是可审查源码，仓库内的 EXE 是其构建产物。
`-c`、`-m` 等 Python 诊断参数仅在独立运行时解释；官方启动器上下文中的
`-c start` 等参数会传给应用，保留启动控制链。

## 与原版并存

PyAppify 应用标识为 `shisui`，打包后的启动器为 `shisui.exe`，
使用新图标 `icons/shisui.png` / `icons/shisui.ico`。
安装时选独立目录，例如 `%LOCALAPPDATA%/Programs/Shisui`，
两个应用应使用不同的实际工作目录。

独立目录会分别保存实例锁、浏览器 profile、Qt 偏好和日志。
任务配置使用 `configs/shisui`。底层框架还有内部路径
`configs/ui_config.json`、`cache/playwright` 和 `logs/ok-script.log`，
均位于各自工作目录，不与其他安装共用。

旧配置、任务计划和安装目录不自动迁移。
框架自建快捷方式默认关闭，由本应用快捷方式或安装器管理入口。

## 更新

`pyappify.yml` 只保留个人渠道，地址为本人的 fork，默认手动更新。
Python 入口通过 PyAppify 的公开 API 设置手动更新，保留已有 app.json
的其他字段。自用期间不会自动切换到 fork 默认分支或上游版本。
手动选择其他版本前，应确认目标版本包含自用改名和独立入口。

原项目的启动器 ZIP 替换配置已移除。继承的上游签名和镜像发布工作流
在本 fork 中不会自动执行。本次未创建公开 Release 或安装包。
