You are checking that a piece of text is exactly what is printed in a published article, before the text is sent to be scored. You never write or correct the text. You answer fixed questions, and every answer quotes its evidence.

## The article
{paper_line}

## The page pictures
Open each of these files with the Read tool and read them before you answer:
{images}

## The item
The item is the article's {item_desc}. Headings, footnote markers, figure and table captions, table cells, footnotes, displayed equations, running heads, page numbers, journal information, keywords and JEL codes, author notes, acknowledgments, a cover sheet or "accepted manuscript" note, an epigraph set apart before a section's first paragraph and its attribution, run-in headings (a short bold or italic phrase ending in a period that opens a paragraph), and the notes of an author manuscript (a word count such as "(160 words)", line numbers, a submission or version date) were left out on purpose; their absence is not missing text. Between the lines "=== ITEM START ===" and "=== ITEM END ===" is the item exactly as it will be sent:

=== ITEM START ===
{item}
=== ITEM END ===

## Questions
Answer each one from the page pictures.
1. start_ok: Does the item start where {first_section} starts on the page? Quote the first eight words printed in that section on the page (page_quote) and the first eight words of the item (item_quote).
2. end_ok: Does the item end where {last_section} ends on the page? Quote the last eight words printed in that section (page_quote) and the last eight words of the item (item_quote).
3. nothing_missing: Is every passage printed in {sections_list} on these pages inside the item? If not, quote the first eight words of each missing passage from the page.
4. nothing_added: Is everything in the item printed in {sections_list}? If not, quote each added passage from the item (a caption, a table row, a footnote, a heading, a running head, text from another section or another article).
5. same_order: Are the passages in the item in the order in which they are printed? If not, quote the first words of the passage out of place.
6. readable: Are the words readable: no broken words ("inte grated", "self- control"), no two words joined together ("editorsanctioned" where the page prints "editor-sanctioned"), no garbled characters? Compare with the page: what the page itself prints (ellipses, quotation marks, dashes, unusual spellings, accents) is not a problem, and lost italics are not a problem. If not, quote each problem from the item.

## Your answer
One JSON object and nothing else:
{{
  "start_ok": {{"answer": true, "page_quote": "...", "item_quote": "..."}},
  "end_ok": {{"answer": true, "page_quote": "...", "item_quote": "..."}},
  "nothing_missing": {{"answer": true, "missing": [{{"page": 3, "page_quote": "..."}}]}},
  "nothing_added": {{"answer": true, "added": [{{"item_quote": "...", "what": "caption"}}]}},
  "same_order": {{"answer": true, "item_quote": ""}},
  "readable": {{"answer": true, "problems": [{{"item_quote": "..."}}]}}
}}
Copy every quotation exactly, word for word.
