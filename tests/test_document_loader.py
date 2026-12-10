from docx import Document

from rag.document_loader import load_documents
from rag.chunking import chunk_documents


def test_all_pdf_articles_and_vpn_markdown_are_loaded():
    docs = load_documents()
    by_source = {}
    for d in docs:
        by_source.setdefault(d["source"], []).append(d)
    assert len(by_source["KB_Email_Configuration.pdf"]) == 11
    assert len(by_source["KB_Laptop_Troubleshooting.pdf"]) == 12
    assert len(by_source["KB_Network_Troubleshooting.pdf"]) == 11
    assert len(by_source["KB_Password_Reset.pdf"]) == 11
    assert len(by_source["vpn_troubleshooting.md"]) == 3
    assert set(by_source) == {"KB_Email_Configuration.pdf", "KB_Laptop_Troubleshooting.pdf",
                              "KB_Network_Troubleshooting.pdf", "KB_Password_Reset.pdf", "vpn_troubleshooting.md"}


def test_old_markdown_articles_are_gone():
    sources = {d["source"] for d in load_documents()}
    for name in ("email_configuration.md", "laptop_troubleshooting.md", "network_issues.md", "password_reset.md"):
        assert name not in sources


def test_citation_metadata_and_clean_text():
    docs = {d["ref_id"]: d for d in load_documents()}
    d = docs["KB-EML-004"]
    assert d["title"] == "I am not receiving emails in Outlook"
    assert d["page"] == 3 and d["source"] == "KB_Email_Configuration.pdf"
    assert "Troubleshooting steps" in d["text"] and "Escalate when" in d["text"]
    assert "Page 3" not in d["text"] and "Dummy KB" not in d["text"]       # running page header removed
    assert "KB-EML-005" not in d["text"]                                    # does not bleed into next article
    assert docs["VPN-02"]["page"] is None and "Authentication failed" in docs["VPN-02"]["title"]


def test_table_of_contents_is_not_indexed():
    docs = load_documents()
    assert not any(d["text"].startswith("Knowledge Base:") for d in docs)
    assert len({d["ref_id"] for d in docs}) == len(docs)                    # unique IDs


def test_chunks_keep_citation_metadata():
    chunks = chunk_documents(load_documents())
    assert all({"ref_id", "title", "source", "page", "chunk", "text"} <= set(c) for c in chunks)
    assert all("path" not in c for c in chunks)


def test_loads_word_and_plain_text_files(monkeypatch, tmp_path):
    text_path = tmp_path / "policy_notes.txt"
    text_path.write_text("Plain-text IT guidance.", encoding="utf-8")

    word_path = tmp_path / "network_guide.docx"
    word = Document()
    word.add_paragraph("Word document guidance.")
    table = word.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Setting"
    table.cell(0, 1).text = "Enabled"
    word.save(word_path)

    monkeypatch.setattr("rag.document_loader.KNOWLEDGE_BASE_PATH", tmp_path)
    docs = {doc["source"]: doc for doc in load_documents()}

    assert docs["policy_notes.txt"]["text"] == "Plain-text IT guidance."
    assert docs["policy_notes.txt"]["page"] is None
    assert "Word document guidance." in docs["network_guide.docx"]["text"]
    assert "Setting | Enabled" in docs["network_guide.docx"]["text"]
