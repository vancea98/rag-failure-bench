from ragbench import corpus

ARTICLES = [
    {
        "title": "Test Topic",
        "paragraphs": [
            {
                "context": "Paragraph zero content.",
                "qas": [
                    {
                        "id": "q0",
                        "question": "What is this?",
                        "is_impossible": False,
                        "answers": [{"text": "Paragraph zero content.", "answer_start": 0}],
                    }
                ],
            },
            {
                "context": "Paragraph one has different content entirely.",
                "qas": [
                    {
                        "id": "q1",
                        "question": "Unanswerable question?",
                        "is_impossible": True,
                        "answers": [],
                        "plausible_answers": [{"text": "guess", "answer_start": 0}],
                    }
                ],
            },
        ],
    }
]


def test_build_documents_concatenates_paragraphs_with_offsets():
    documents = corpus.build_documents(ARTICLES)
    doc = documents["Test Topic"]

    assert "Paragraph zero content." in doc.page_content
    assert "Paragraph one has different content entirely." in doc.page_content
    assert doc.metadata["paragraph_offsets"][0] == 0
    # second paragraph starts right after "para 0 text" + the "\n\n" joiner
    expected_second_offset = len("Paragraph zero content.") + 2
    assert doc.metadata["paragraph_offsets"][1] == expected_second_offset


def test_paragraph_index_for_offset_maps_back_correctly():
    documents = corpus.build_documents(ARTICLES)
    doc = documents["Test Topic"]

    assert corpus.paragraph_index_for_offset(doc, 0) == 0
    second_offset = doc.metadata["paragraph_offsets"][1]
    assert corpus.paragraph_index_for_offset(doc, second_offset) == 1
    assert corpus.paragraph_index_for_offset(doc, second_offset + 5) == 1


def test_build_golden_set_mixes_answerable_and_unanswerable():
    documents = corpus.build_documents(ARTICLES)
    golden = corpus.build_golden_set(
        ARTICLES, documents, sample_size=2, seed=1, unanswerable_fraction=0.5
    )

    assert len(golden) == 2
    impossibles = [q for q in golden if q.is_impossible]
    answerables = [q for q in golden if not q.is_impossible]
    assert len(impossibles) == 1
    assert len(answerables) == 1
    assert answerables[0].gold_answer == "Paragraph zero content."
    assert impossibles[0].gold_answer is None
