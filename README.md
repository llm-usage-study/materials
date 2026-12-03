# Overview

The data and code in this folder reproduce all figures of "Quantifying Large Language Model Usage in Marketing and
Consumer Research" and all figures and tables of its web appendix. In the article, we measure how much of the text of the
research articles published online in seven marketing journals from January 1, 2019, to December 1, 2026, was written
or edited with large language models (LLMs). We use two primary measures, Pangram and the distributional estimate of
Liang et al. (2025), and a set of linguistic markers. The numbers behind each figure and table are in the
`data/estimates` directory, and the scripts in the `code` directory draw each figure and table from them. The data
are licensed under a Creative Commons Attribution 4.0 International License, and the code under the MIT License. See
`LICENSE` for details.

# Data

## Main dataset: `data/articles.csv`

`articles.csv` lists the 5,534 records that we found for the *Journal of Consumer Research* (JCR), the *Journal
of Consumer Psychology* (JCP), the *Journal of Marketing Research* (JMR), the *Journal of Marketing* (JM), *Marketing
Science*, the *Journal of the Academy of Marketing Science* (JAMS) and the *International Journal of Research in
Marketing* (IJRM). It contains one row for each record: its DOI, journal, volume and issue, the date on which it first
appeared online, its type, and whether it appeared online within the dates of the study. The records were found in
Crossref and OpenAlex by each journal's ISSNs. Web Appendix A of the article describes the search and the exclusions.
The file contains no text of any article and no measure of any article.

## Measures of each article: `data/articles_measures.csv`

`articles_measures.csv` contains one row for each article whose text we checked, with every measure that we computed
for it. Each article is named by a random identifier, which is not derived from its DOI, so the rows of this file
cannot be joined to `articles.csv`. Each row gives the article's journal, its year of first online publication, its
type, what the article says about the use of AI, and the total length of the four parts that we analyzed (the
abstract, the introduction, the conceptual background and the general discussion), in bins of words. It also gives
whether Pangram scored the article, whether Pangram labeled at least one passage of it AI-generated, Pangram's shares
of AI-generated and AI-assisted words and of AI-generated sentences, and the rate of each linguistic marker per 1,000
words (for a marker that is a statistic rather than a count, its mean). The values are rounded so that a row cannot
be matched to an article: Pangram's shares to whole percent, and the markers to one decimal. Where fewer than five
articles share a journal, year, type, statement and length, we give the year as a range, combine the kinds of
statement, or leave the length, the type, the statement or the journal out, until every such group has at least five
articles. The file contains no DOI, title, author, institution, volume, issue, page,
exact date or text.

## Estimates: `data/estimates/`

Each file of estimates gives the estimates by journal, period and part of the article, with the number of articles,
sentences or paragraphs behind each row. Each table file gives the rows of one table as printed in the web appendix,
and each file ending in `_title_and_note.csv` or `_note.csv` gives that table's title or note. No value is given for
a group of fewer than 5 articles or of fewer than 5 edited paragraphs; the group's count is kept, and its cells are
empty. In the printed tables, these cells read "fewer than 5 articles" or "fewer than 5 paragraphs".
`column_types.csv` gives the type of each column, so that a printed cell can be read back exactly. The files
`figure_1_next_word.json`, `figure_2_numbers.json`, `figure_3_words.json` and `figure_7_bootstrap.json` give the
numbers that Figures 1, 2, 3 and 7 print. `estimate_comparison.json` gives the two distributional estimates that
Figure 4 compares, that of Liang et al. (2025) and ours, and `estimate_comparison_intervals.json` gives the
intervals of our estimate for the articles of 2021, from bootstrap samples on which we refitted it.

## Full tables of the web appendix: `results/tables/`

Several tables of the web appendix are printed in short form, and others are not printed at all. For each of them,
this directory contains every row of the table, in a file named after the table: the file that the web appendix calls
"file WA-C3 of the shared materials" is `results/tables/wa-c3.csv`. `web_appendix_tables.py` writes the same files
again to `paper/tables/full/`. Figure 7 is drawn from `results/tables/wa-e3.csv`, which gives every form and word
that we counted, in 2019 to 2022 and in 2023 to 2026.

## Word distributions: `data/word_distributions/`

This directory contains, for each word, the logarithm of the share of human sentences and of the share of LLM
sentences that contain it (245 files). The parts of the article are the abstract, the introduction, the
conceptual background, the general discussion, and the first three together (`front`). For the vocabulary of all
words, there is one file for each part and each family of models (ChatGPT, Claude, Gemini, and the three together);
for the vocabularies of adjectives, adverbs and verbs, there is one file for each part, with the three families
together. In `leave_half_out/`, each file is fitted again without one half-year from 2019 to 2021, and the estimate
for that half-year uses it. With these files, the distributional estimate can be computed
on any group of sentences without the articles' text.

# Prompts: `prompts/`

This directory contains the prompts with which the models wrote and edited text, word for word, as the models
received them. In `prompts/text_check/`, we give the prompts with which language models checked and corrected the text
of each article against the pages of its PDF (Web Appendix B.3).

# Settings: `config/study.yaml`

In `config/study.yaml`, we set the choices of the study that the scripts read, such as the journals, the dates of the
study and the date of ChatGPT's release.

# Code

## Drawing the figures and tables: `code/`

Each script draws one figure or table of the article or the web appendix from the files in `data/estimates`:

* **`figure_1.py`**: Figure 1, why the text of an LLM differs from human text, with the numbers that
  `figure_1_data.py` reads.
* **`figure_2.py`**: Figure 2, how Pangram reads a text.
* **`figure_3.py`**: Figure 3, how the distributional estimate works.
* **`figure_4.py`**: Figure 4, the original and the adapted distributional estimate on human text and on known
  shares.
* **`figure_5.py`**: Figure 5, LLM text in each journal, by year.
* **`figure_6.py`**: Figure 6, the distributional estimate in each part of the articles, by year.
* **`figure_7.py`**: Figure 7, the change in the marketing journals' writing from 2019-2022 to 2023-2026: sentence
  forms, punctuation, dense prose and common AI words.
* **`web_appendix_figure_a1.py`**: Figure WA-A1, from the census to the measures.
* **`web_appendix_figure_d1.py`**: Figure WA-D1, validation of the distributional estimate with known shares.
* **`web_appendix_figure_d2.py`**: Figure WA-D2, the same validation for each part and vocabulary.
* **`web_appendix_figure_d3.py`**: Figure WA-D3, the distributional estimate minus each journal's estimate of 2022.
* **`web_appendix_figure_e2.py`**: Figure WA-E2, frequency of linguistic markers, by half-year.
* **`web_appendix_figure_f1.py`**: Figure WA-F1, statements of AI use against Pangram's share, by year.
* **`web_appendix_figure_g1.py`**: Figure WA-G1, each measure on the edited paragraphs, by kind of editing.
* **`web_appendix_figure_i1.py`**: Figure WA-I1, the two primary measures by journal and year.
* **`web_appendix_figure_i2.py`**: Figure WA-I2, the two primary measures pooled across the journals, by half-year.
* **`web_appendix_figure_k1.py`**: Figure WA-K1, the distributional estimate by article and author characteristics.
* **`web_appendix_tables.py`**: the tables of the web appendix, their full rows, and Figure WA-E1, the rate of every
  marker counted.
* **`web_appendix_table_i7.py`**: Table WA-I7, the shares reported in published studies of LLM text, beside ours.
* **`results_numbers.py`**: every measure in 2019 to 2022, in the latest half-year and on the edited
  paragraphs (`data/estimates/results_numbers.csv`), and the numbers that the article reports from them.
* **`census_by_journal.py`**: the research articles by journal and year of first online publication
  (`paper/tables/census_by_journal.csv`).

`figstyle.py`, `draw.py`, `pangram_levels.py`, `pangram_prevalence.py` and `pangram_tables.py` contain the functions
that the scripts share, `estimate_dir.py` names the folder of the estimates that they read, and `src/common/` contains
the settings that they read. The code of Liang et al. (2025) for
the distributional estimate is in `src/estimate/liang/`, unchanged, with its license.

## Adapted distributional estimator: `code/adapted_estimator/`

`code/adapted_estimator/` is a self-contained Python package for running the adapted distributional estimator on another
corpus of journal articles (one sentence per row, with its journal, year, section and text, together with LLM
sentences). It runs all five steps of the adapted method (word tables by section, removal of citations and statistical
apparatus on both sides, Empirical-Bayes journal word tables with a shared LLM shift, journal-specific LLM shifts
shrunk toward the shared shift, and out-of-fold calibration with winsorized log ratios and shrunk journal offsets) and
comes with a worked example on public arXiv abstracts (`example/run_example.py`). See `code/adapted_estimator/README.md`
for the formulas, input format and commands.

## Instructions

To draw every figure and table, install the packages in `requirements.txt` and run each script from the top directory
of this folder, for example:

    pip install -r requirements.txt
    python code/figure_4.py

Run the tables first, because some figures read the files that they write, in this order: `results_numbers.py`,
`census_by_journal.py`, `web_appendix_table_i7.py` and `web_appendix_tables.py`, then the figure scripts in any
order. Each script writes its figure to `paper/figures/`, its table to `paper/tables/` and the numbers that we report
from it in the article to `paper/numbers/<name>.json`, inside this folder. Figures 1, 2, 3 and 7 and Figure WA-A1
are written as SVG files; the folder contains no program that converts them to PDF.

# What is not shared, and why

The text of the articles is not in this folder, because the publishers of the seven journals own its copyright. For
the same reason, the folder contains no paragraph that a language model wrote from an article's paragraph and no file
from which a reader could recover the text of an article. No measure in this folder is given with the name or the DOI
of an article, because a detector's score is not sufficient evidence about how one article was written. The estimates
are for groups of articles, the measures of each article are under a random identifier, and the word distributions
contain only the share of sentences in which each word appears.

# Licenses

The code in `code/` and `src/common/` is released under the MIT License, and the data in `data/` under the Creative
Commons Attribution 4.0 International License. The code in `src/estimate/liang/` is the code of Liang et al. (2025),
under its own MIT License, which is in that folder. See `LICENSE` for details.

# Requirements

The scripts need Python 3 and the packages listed in `requirements.txt`. The figures use the Arial font; on a computer
without Arial, the scripts use the nearest font that matplotlib finds, and the letters of the figures differ slightly.

# References

Liang, Weixin, Yaohui Zhang, Zhengxuan Wu, Haley Lepp, Wenlong Ji, Xuandong Zhao, Hancheng Cao, Sheng Liu, Siyu He,
Zhi Huang, Diyi Yang, Christopher Potts, Christopher D. Manning, and James Zou (2025), "Quantifying Large Language
Model Usage in Scientific Papers," *Nature Human Behaviour*, 9 (12), 2599–2609.
