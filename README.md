# MotionForgeAI GPU Worker 1.1.2

这是 MotionForge AI 桌面端连接客户自有 GPU 的最小公开组件，可用于 AutoDL 镜像、Linux 云电脑和 Windows 本地 GPU 电脑。

它只负责以下内容：

- 安装 MotionForge GPU Agent；
- 将 MotionForge 授权 LoRA 节点安装到已有 ComfyUI；
- 用桌面端生成的一次性配对码绑定设备；
- 启动或停止 ComfyUI 与 Agent；
- 在不执行推理的前提下检查控制平面、ComfyUI 和必要节点；
- 保存 AutoDL 镜像前检查密钥、LoRA、日志和输出残留。

本仓库不复制 Wan2.2 权重，镜像通过 AutoDL.Art 公共模型软链接调用高噪、低噪、VAE 与 UMT5。镜像不包含用户 LoRA、NAS 地址、设备凭据、桌面端私有源码或历史输出。客户授权 LoRA 由 MotionForge GPU Agent 在任务执行期间获取，ComfyUI 不应直接访问 NAS。MotionForge 授权节点在客户镜像中以 Linux x86_64 CPython 3.12 二进制扩展交付。

安装器只接受 HTTPS Python 依赖源，并使用随包发布的精确版本锁文件和已校验 Agent wheel。受限网络可通过 `--pip-index-url https://可信镜像/simple` 指定可信 HTTPS 镜像；明文 HTTP 源会被拒绝。

## 客户怎么使用

### AutoDL 镜像

1. 从 `MotionForgeAI-1.1.2` 镜像创建实例。
2. 在终端进入 `/root/motionforgeai-gpu-worker`。
3. 在 MotionForge AI 桌面端打开“GPU 设备”，点击“生成配对码”。
4. 运行 `./pair.sh`，按提示输入一次性配对码。
5. 运行 `./start.sh`。
6. 回到 MotionForge AI，看到 GPU 设备在线后即可提交任务。

配对码和设备凭据不能提前写入镜像。每个客户实例都必须单独配对。

### Windows 本地 GPU 电脑

准备 Python 3.11、3.12 或 3.13，并先安装可正常启动的 ComfyUI 与所需 Wan2.2 基础模型。PowerShell 中执行：

```powershell
.\install.ps1 -ComfyUIPath "D:\ComfyUI" -ControlPlane "https://你的正式域名"
.\pair.ps1
.\start.ps1
```

本地电脑推理能力必须按实际显卡和工作流单独验收；本包的无 GPU 验证不代表 Wan2.2 能在该电脑完成生成。

### Linux 云电脑或本地 GPU 电脑

```bash
chmod +x install.sh pair.sh start.sh stop.sh
./install.sh --comfyui-dir /root/ComfyUI \
  --comfyui-python /root/miniconda3/bin/python \
  --control-plane https://你的正式域名 \
  --comfyui-arg=--listen \
  --comfyui-arg=127.0.0.1 \
  --comfyui-arg=--port \
  --comfyui-arg=8188
./pair.sh
./start.sh
```

ComfyUI 应只监听 `127.0.0.1:8188`。GPU Agent 主动连接 MotionForge HTTPS 控制平面，不需要把 8188 暴露到公网。

## 不推理连接验收

```bash
python3 worker.py doctor
```

该检查只访问控制平面 `/health`、ComfyUI `/system_stats` 和 `/object_info`，并确认 `MotionForgeLicensedLoraLoaderModelOnlyV2` 节点存在，不会提交生成任务。

完成配对后可附加检查设备身份：

```bash
python3 worker.py doctor --paired
```

## AutoDL 保存镜像前门禁

先停止实例中的服务，再运行：

```bash
python3 worker.py image-audit --target /root
python3 worker.py self-test
```

`image-audit` 必须为 `PASSED`。发现以下内容时不得保存或发布镜像：

- SSH、Jupyter、GitHub 或其他私钥/凭据；
- 已配对的 `agent.json`、设备私钥或状态文件；
- 普通文件形式的 `.safetensors`、`.ckpt`、`.pt`、`.pth` 或 `.bin`；
- ComfyUI 输出视频、图片、日志或测试残留。

AutoDL 审核要求的最小代码验证：

```bash
cd /root/motionforgeai-gpu-worker
python3 worker.py self-test
```

## AutoDL Art 发布资料

- GitHub 仓库建议名：`motionforgeai-gpu-worker`
- 镜像名称：`MotionForgeAI-1.1.2`
- 镜像描述：`MotionForge AI Wan2.2 GPU Worker，包含固定版本 ComfyUI、GPU Agent、MF 工作流和授权节点。`

## 发布边界

当前 MotionForge 自有代码的公开授权条款尚未由项目所有者确定。本仓库在条款确定前不得对外声称开源，也不得自行添加第三方开源许可证。第三方组件仍受各自许可证约束，详见 `THIRD_PARTY_NOTICES.md`。
