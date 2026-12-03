You are labelling the text blocks of one published research article so that we can cut out four of its sections exactly as the authors wrote them. You never write, correct or summarise the article's text. You only assign labels to the numbered blocks below, and you answer in JSON.

## The article
{paper_line}

## The blocks
Each block is one block of text from the PDF's own text layer, in reading order (page, then left column before right column). For each block you see its id, its page, its column (L, R or full width W), its vertical position on the page (y, in points from the top, out of about 790), its font size (the body text is {body_size} pt), its style (b bold, i italic), and its full text.

{blocks}

## The outline that a parser found (headings only; often wrong, use it as a hint)
{outline}

## Labels
Give every block exactly one label.

Text we score:
- abstract: the article's abstract (not the keywords).
- introduction: the opening text of the article, from its first paragraph to the first heading of the theory or conceptual background. Many articles have no "Introduction" heading; the opening paragraphs are still the introduction.
- theory: every passage after the introduction and before the first study, model or data section: the theory or conceptual background, the literature review, the hypotheses, the conceptual framework, the overview of studies or of the research.
- general_discussion: the closing discussion of the article as a whole, after the last study, model or empirical analysis: the general discussion with its theoretical contributions, managerial or practical implications, limitations, future research and conclusion. When the article has no general discussion, its Conclusion (or Concluding Remarks, Discussion, Implications) section is the general_discussion, with its implications and limitations.

Text we keep apart:
- study: everything that belongs to a study, a model or an empirical analysis: the study's opening paragraph ("In Study 1, we..."), its pretests, method, results and its own discussion; a model's set-up, assumptions, propositions, proofs, equilibrium analysis and extensions; the data, the institutional setting or empirical context, the identification strategy, the estimation, the results and robustness checks. A study's own discussion is "study", even when its heading is just "Discussion".

Text we leave out:
- heading: any section or subsection heading, run-in headings excepted (a run-in heading such as "Design." at the start of a paragraph is labelled with its paragraph; the code then leaves it out by its bold or italic font).
- title, byline, author_note (the authors' affiliations and contact details), keywords, journal_info (journal name, volume, DOI, copyright, "Article", reuse notices, dates received and accepted), manuscript_note (in an author manuscript: a word count such as "(160 words)", margin line numbers, a submission, version or draft date, a cover sheet), running_head, page_number.
- caption (figure and table titles and their notes), table (cells of a table), figure_text (words printed inside a figure), footnote, equation (a displayed equation on its own line).
- epigraph: a quotation set apart before a section's first paragraph (a saying, a line from a book, a quoted post), with its attribution ("—Retweeted by ..."); a quotation inside the authors' own paragraph is not an epigraph and stays.
- model_output_quote: a passage that quotes text written by a language model (a prompt's answer shown as an example or a stimulus), when it stands as its own block.
- references, acknowledgments, funding_or_conflicts, appendix (appendices and web appendix text), other_excluded (anything else that is not the authors' running prose; say why in "notes").

## Kinds of article
First decide the article's kind and apply the matching rule:
- empirical: has one or more studies. If it has a single study, its final discussion of the article as a whole is general_discussion.
- conceptual: no studies. The abstract and the introduction as above; theory is every body section from the end of the introduction up to the final discussion; general_discussion is the final section or sections (discussion, implications, future research, conclusion).
- analytical: a mathematical model with or without data (common in Marketing Science). The model's set-up, propositions, proofs and analysis are "study"; the introduction, the literature review and the verbal framing before the first model section are introduction and theory; the closing discussion or Conclusion is general_discussion.
- empirical_model: an econometric or structural analysis of field data (common in Marketing Science and JMR). The data, setting, model, estimation and results sections are "study"; everything before the first of them is introduction and theory; the closing discussion or Conclusion is general_discussion.
- meta_analysis: the literature and hypotheses are theory; the meta-analysis's method and results are "study"; the final discussion is general_discussion.
- commentary: a commentary, a reply, an editorial or a curation's introduction. The whole body text is "introduction" unless it has a clearly separate final discussion.
- other: say what it is in "notes" and label as close to these rules as you can.

## Splitting a block
If one block holds text of two labels (for example the last lines of the theory and the heading or first words of Study 1), split it: name the block, and quote the first five to eight words of the second part exactly as they appear in the block, with the label of each part. Use a split only when a block really holds two labels.

## Your answer
Answer with one JSON object and nothing else:
{{
  "kind": "empirical | conceptual | analytical | empirical_model | meta_analysis | commentary | other",
  "kind_reason": "one sentence",
  "labels": [["B001-B006", "journal_info"], ["B007", "abstract"], ...],
  "splits": [{{"block": "B058", "before": "exact first words of the second part", "label_before": "theory", "label_after": "heading"}}],
  "notes": "anything unusual: text that seems missing, out of order, or from another article; blocks you were unsure about and why"
}}
Ranges such as "B010-B045" give one label to every block from B010 to B045. Cover every block exactly once.
