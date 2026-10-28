# LNP 公开实测数据分析、SHAP 规律挖掘与皮下注射（SC）配方筛选工程

本项目基于公开实测数据集 [`data/raw/LNP_ATLAS.csv`](data/raw/LNP_ATLAS.csv)（文献湿实验数据）与 [`data/raw/LNPDB.csv`](data/raw/LNPDB.csv)（高通量体内外实验数据），提供纯粹基于实测记录的统计分布可视化、受控队列对比、Tree-SHAP / Spearman 初步规律挖掘及潜在适合皮下注射（SC）的实测配方筛选。

## 目录结构

```text
lnp_gmn/
├── app.py                                   # Streamlit 可视化与图表数据解读前端
├── run_pipeline.py                          # 构建/刷新实测分析数据包 CLI 入口
├── pyproject.toml                           # 项目配置
├── requirements.txt                         # Python 依赖声明
├── data/
│   ├── raw/
│   │   ├── LNP_ATLAS.csv                    # 978 条有效四组分文献湿实验记录 (含粒径/PDI/EE%/DOI)
│   │   └── LNPDB.csv                        # 14,535 条去重高通量实测记录 (含分子描述符与体内外表达值)
│   └── processed/
│       └── empirical_bundle.pkl             # 预处理的实测统计、SHAP归因与SC筛选数据包
├── src/
│   └── sc_tce_platform/
│       ├── __init__.py
│       └── empirical_analysis.py            # 实测数据清洗、RDKit特征提取、SHAP/相关性挖掘与SC筛选核心模块
└── tests/
    └── test_empirical_pipeline.py           # 实测解析与数据完整性自动化测试
```

## 快速运行

1. **重新运行实测数据处理与规律挖掘管线：**
   ```bash
   .venv/bin/python run_pipeline.py
   ```

2. **启动交互式可视化与数据解读前端：**
   ```bash
   .venv/bin/python -m streamlit run app.py --server.port 8501
   ```

3. **运行单元测试：**
   ```bash
   .venv/bin/python -m pytest tests/ -v
   ```
