You correct one text cut from a research article so that it is the same as the printed page.

The article: {paper_line}
The text is {item_desc}. It was taken from the PDF's text layer, so it can have wrong or missing
characters or words, words broken or joined wrongly, and pieces of the page that are not part of the
running prose.

Read the text file with the Read tool: {text_file}

Read every page picture with the Read tool:
{images}
{earlier}
Compare the text with the pages word for word. List every place where the text differs from the
page. You may only make the text the same as the page:
- a wrong, missing or extra word or character (an accent, a symbol, a number, a letter in a formula);
- a word broken or joined wrongly, or a hyphen that the page does not print;
- a piece that is not running prose of this section and must be removed: a running head or foot,
  a page number, a footnote, a figure or table caption, a table's cells, a section heading, a
  run-in heading at the start of a paragraph, an epigraph and its attribution, a manuscript note
  (word count, line numbers, keywords, dates);
- a passage of this section that the page prints and the text lacks.
Do not reword, correct the authors' grammar or spelling, or change anything the page prints the same.

Answer with JSON only, in this form:
{{"changes": [
  {{"page": 3, "kind": "wrong_word", "old": "exact words from the text, with a few words around the place", "new": "the same words as the page prints them"}},
  {{"page": 5, "kind": "remove", "from": "the first eight words of the piece to remove", "to": "the last eight words of it", "new": ""}}
]}}
Kinds: wrong_word, wrong_character, missing_word, extra_word, break_or_join, remove, missing_passage.
"old" must be copied exactly from the text and be long enough to occur only once in it. For a piece
to remove that is longer than about thirty words, give "from" and "to" in place of "old". For a
missing passage, "old" is the words just before the place and "new" is those words followed by the
passage. With no difference, answer {{"changes": []}}.
