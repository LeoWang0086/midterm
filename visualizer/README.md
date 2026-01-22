# 多轮对话可视化前端

简洁的网页查看器，一次展示一条 JSONL 语料，并提供跳转、过滤和元信息查看。

## 使用方式
1. 终端启动本地静态服务（建议在仓库根目录）：
   ```bash
   python3 -m http.server 8000
   ```
2. 浏览器打开 `http://localhost:8000/visualizer/`。
3. 功能：
   - **加载默认语料**：点击“加载默认语料”，读取 `data_rewrite_out/sft_rewritten_multiagent_optimized.jsonl`。
   - **上传文件**：选择本地 `.jsonl` / `.txt` / `.json` 文件。
   - **跳转**：输入 `Dialogue ID` 快速定位。
   - **关键词过滤**：在内容中按关键词过滤，回车生效。
   - **导航**：上一条 / 下一条 切换对话。

> 提示：直接双击 `index.html` 以 file:// 打开时，浏览器可能阻止读取本地文件；用本地服务可避免此问题。
