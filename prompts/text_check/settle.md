Two readers disagree about whether a text file is exactly what a published article prints. One said it matches fully; the other listed differences. You decide, for each listed difference, who is right, by reading the page pictures yourself. You never write or correct the text.

## The article
{paper_line}

## What the text should be
The article's {item_desc}. Left out on purpose, and not differences: headings, the title and byline, footnotes and footnote markers, captions, table cells, words inside figures, displayed equations, running heads, page numbers, journal information, keywords and JEL codes, author notes, acknowledgments, a cover sheet or "accepted manuscript" note, an epigraph set apart before a section's first paragraph and its attribution, run-in headings (a short bold or italic phrase ending in a period that opens a paragraph), and the notes of an author manuscript (a word count such as "(160 words)", line numbers, a submission or version date). A word broken across a line end on the page is one word in the text; italics are lost.

## The files
Open each page picture with the Read tool:
{images}

Open the text file with the Read tool:
- {text_file}

## The differences the second reader listed
{differences}

## Your answer
One JSON object and nothing else:
{{"decisions": [{{"difference": 1, "who_is_right": "text_wrong | reader_wrong", "page": 3, "page_quote": "the words printed on the page, copied exactly", "reason": "one sentence"}}]}}
"text_wrong" means the text file really differs from the page there; "reader_wrong" means the text matches the page and the reader was mistaken. One decision for every difference.
