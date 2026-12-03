# Public example data sources

The three compressed CSV files in this folder contain only public arXiv abstract sentences and public ChatGPT-generated
abstract sentences. No publisher-owned text appears in this folder.

1. `arxiv_human.csv.gz` (20,884 sentences across three arXiv fields: CS, Math and Phys; years 2021 to 2024):
   - Source: `Weixin-Liang/Mapping-the-Increasing-Use-of-LLMs-in-Scientific-Papers` on GitHub
     (`data/inference_data/arxiv/{CS,Math,Phys}/{2021,2022,2023,2024}_{1,4,7,10|9}.parquet`).
   - License: MIT License (Liang et al., 2025, *Nature Human Behaviour*, 9 (12), 2599 to 2609).
   - Sampling: first 80 papers per quarter in 2021 (fit year, four quarterly folds `2021Q1` to `2021Q4`) and first 60
     papers per quarter in 2022, 2023 and 2024, keeping sentences of more than one word.

2. `arxiv_model_fit.csv.gz` (2,880 sentences) and `arxiv_model_val.csv.gz` (1,439 sentences):
   - Source: `NicolaiSivesind/ChatGPT-Research-Abstracts` on Hugging Face (`research_abstracts-final.csv`).
   - License: Creative Commons (CC) license as stated in the dataset card.
   - Sampling: English abstracts matched to CS, Math and Phys by field terms in the real abstract; the first 160 matched
     ChatGPT-generated abstracts per field (up to 6 sentences each) form the 2021 model fit set (`arxiv_model_fit.csv.gz`,
     split evenly across `2021Q1` to `2021Q4`), and the next 80 per field form the validation set, not used in the fit
     (`arxiv_model_val.csv.gz`).
