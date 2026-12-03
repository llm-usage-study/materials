You label the sections of one research article so that its texts can be cut.

The article: {paper_line}

Below is every section of the article's body as the publisher tagged it, in order: its number, its
heading path, the number of words, and its first words.

{units}

Give each section one label:
- introduction: the opening text of the article, from its first paragraph to the first heading of the theory or conceptual background.
- theory: every section after the introduction and before the first study, model or data section: the theory or conceptual background, the literature review, the hypotheses, the conceptual framework, the overview of studies or of the research.
- study: a study, an experiment, a model, the data, the method, the estimation or the results, and the discussion of one study.
- general_discussion: the closing discussion of the article as a whole, after the last study, model or empirical analysis: the general discussion with its contributions, managerial or practical implications, limitations, future research and conclusion. When the article has no general discussion, its Conclusion (or Concluding Remarks, Discussion, Implications) section is the general_discussion.
- other: anything else (acknowledgments, an appendix, a declaration, keywords, highlights).

For a conceptual article with no studies, theory is every body section from the end of the introduction up to the final discussion, and general_discussion is the final section or sections (discussion, implications, future research, conclusion). A commentary or editorial with no separate final discussion is all introduction.

Answer with JSON only: {{"labels": [["U01", "introduction"], ["U02", "theory"], ...]}}, one entry for every section.
