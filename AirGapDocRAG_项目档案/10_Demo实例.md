[目录索引](./00_目录索引.md) | [上一章：九、环境与安装](./09_环境与安装.md) | [下一章：十一、当前状态与下一步](./11_当前状态与下一步.md) | [完整合订本](./AirGapDocRAG_项目档案_完整版.md)

> 档案定位：本文件为 `AirGapDocRAG（WePocketModel 社区 Demo）` 工程排障与复现长期档案的分章文件，所有数据、路径、报错原文与结论均严格取自 2026-12-04 至 2026-12-08 的实际工作记录；记录中未出现的信息统一标注「未提及」，未经实测项标注「未实测」或「待确认」。

---

# 十、Demo 实例

### 实例 1：GB10 CUDA 单次裸 IP 检索（短文本小字召回）
- **输入**：`POST /api/ask` 或 CLI `--query "10.88.10.10" --scope all --top-k 4 --gate-threshold 0.50`
- **关键实测输出**：
  ```text
  route: single_page_qa cited: [2] top_gate: 0.9672 total_s: 3.442
  ```
- **验证了什么**：验证 5 区域重叠块向量 + BM25 RRF 与短词生成提示改写生效——仅输入角落 IP 也能排第 1 命中 Page 2（门控 `96.72%`）并输出完整中文拓扑解释而非单字复读。

### 实例 2：GB10 CUDA 实时流式阶段推送（`/api/ask-stream`）
- **输入**：`curl -sN -X POST http://127.0.0.1:7860/api/ask-stream -H "Content-Type: application/json" -d '{"query":"拓扑","scope":"all","top_k":4,"gate_threshold":0.5}'`
- **关键实测输出（原文）**：
  ```text
  recall {'event': 'recall', 'seconds': 0.742, 'pages': [2, 9, 10, 6], 'top_sim': 0.601}
  decide {'event': 'decide', 'seconds': 2.115, 'kept_pages': [2], 'inspected_count': 4, 'expanded': False, 'top_page': 2, 'top_gate': 0.9746, 'final_route': 'single_page_qa', 'sufficiency_level': 2, 'abstained': False, 'generating_pages': [2]}
  done {'route': 'single_page_qa', 'cited': [2], 'total_s': 5.481}
  ```
- **验证了什么**：验证后端真实分阶段推送召回页码、J-slot 相关性（`97.46%`）与路由决策，前端不再显示静态假加载条，并在 `decide` 阶段即联动切换右侧高清原图。

### 实例 3：GB10 CUDA 局部截图反查原件与越界零解码拒答
- **局部截图输入**：Tab 2 一键试测「拓扑图局部截图」（裁掉标题与页码的 `Page 2` 片段）
  - **实测输出**：`0.169s`，视觉相似度 **`99.6%`**，锁定 `星辰办公本Pro_产品定价与部署手册.pptx · 第 2/3 页`（`Page 2`）。
- **越界拒答输入**：`"公司食堂下周三的午餐菜单和园区班车发车时间表是什么？"`
  - **实测输出**：自动扩窗复核 8 页候选，最高分仅 `0.5%`（`L0 无关`），触发 `无依据拒答`，**生成耗时 `0.0s`**（总耗时 `3.211s`）。
- **验证了什么**：验证 `E-slot` 图像反查毫秒级定位能力，以及无依据时由 `J-slot` 拦截跳过解码、不产生幻觉。

### 实例 4：Apple M3 Pro 18 GB（MLX BF16，零 PyTorch）9 题完整实测
- **运行命令**：`python demos/airgap-doc-rag/app.py eval --model ./checkpoints/WePocketModel1.0-2B-MLX --local-files-only --json-out output/m3_eval.json --html-out output/m3_report.html`
- **关键实测输出（原文摘录）**：
  ```text
  [WePM Ready] model=./checkpoints/WePocketModel1.0-2B-MLX backend=mlx device=apple-silicon precision=bf16 load=4.80s | indexed=11 pages (encoded=11, cached=0, 53.141s)
  [WePM Ready] ... load=1.62s | indexed=11 pages (encoded=0, cached=11, 0.007s)

  1) zh_product_pricing      Route: single_page_qa | P1 KEEP noul=0.9887 | total=17.533s | MGVB 7875->3584 (-54.5%)
  2) zh_topology_diagram     Route: single_page_qa | P2 KEEP noul=0.9176 | total=15.910s
  3) zh_sales_chart          Route: single_page_qa | P3 KEEP noul=0.9767 | total=16.247s
  4) zh_warranty_stamped     Route: single_page_qa | P4 KEEP noul=0.9560 | total=16.990s
  5) zh_abstain              Route: abstain | 5 页复核，最高 noul=0.0018 | total=14.208s (gen=0.000s)
  6) single_page_kpi         Route: single_page_qa | P6 KEEP noul=0.9850 | total=36.687s (route=17.427s)
  7) cross_lingual_cn_region Route: single_page_qa | P9 KEEP noul=0.9543 | total=21.310s
  8) cross_page_compare      Route: abstain ❌ | P7 noul=0.4971 (<0.50) | total=16.694s
  9) out_of_scope_abstain    Route: abstain | 6 页扩窗复核，最高 noul=0.0387 | total=30.000s (gen=0.000s)
  ```
- **验证了什么**：验证零 PyTorch 的 Apple Silicon MLX 自动识别与单线程 Metal 串行队列（通俗说：单人窗口排队机，防止多线程抢苹果显卡闪退）在 M3 Pro 上完整跑通（冷加载 `4.80s`、热加载 `1.62s`、缓存建库 `0.007s`、峰值内存 `~9.0 GiB`、默认阈值 `8/9` 命中），并暴露出 `0.4971` BF16 边界差与拒答阶段多余视觉前向的优化点。

---

[目录索引](./00_目录索引.md) | [上一章：九、环境与安装](./09_环境与安装.md) | [下一章：十一、当前状态与下一步](./11_当前状态与下一步.md) | [完整合订本](./AirGapDocRAG_项目档案_完整版.md)
