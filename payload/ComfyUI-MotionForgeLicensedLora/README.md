# ComfyUI-MotionForgeLicensedLora

MotionForge GPU Agent 使用的最小自定义节点。节点只接受位于
`MOTIONFORGE_LEASE_ROOT` 下的短期解密文件，从而避免 API 工作流任意读取磁盘上的 LoRA。

## 安装

将本目录复制到：

```text
ComfyUI/custom_nodes/ComfyUI-MotionForgeLicensedLora
```

重新启动 ComfyUI，然后在 `/object_info` 中应能看到：

- `MotionForgeLicensedLoraLoaderV2`
- `MotionForgeLicensedLoraLoaderModelOnlyV2`
- `MotionForgeLicensedLoraLoader`
- `MotionForgeLicensedLoraLoaderModelOnly`

生产工作流必须使用 V2 节点；无 `V2` 后缀的节点只保留用于旧工作流迁移。

启动 ComfyUI 时必须让它与 GPU Agent 使用同一配置文件：

```bash
export MOTIONFORGE_AGENT_CONFIG=/absolute/path/to/agent.json
python main.py --listen 127.0.0.1 --port 8188
```

## 注意

客户拥有机器管理员权限时，任何本地推理方案都无法对权重提供绝对不可提取保证。
本节点的目标是授权、完整性检查、短期材料化和降低普通复制风险，而不是声称绝对 DRM。
