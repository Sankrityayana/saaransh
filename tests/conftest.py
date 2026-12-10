# Shared fixtures: real files of each supported type, built once per session.
import pytest


@pytest.fixture(scope="session")
def text_pdf(tmp_path_factory):
    import pymupdf
    path = tmp_path_factory.mktemp("fixtures") / "text.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 100), "INVOICE INV-2024-0042")
    p1.insert_text((72, 130), "Amount: Rs 1,24,500")
    p1.insert_text((72, 160), "The goods in this docu-")
    p1.insert_text((72, 180), "ment were delivered.")
    doc.new_page().insert_text((72, 100), "Terms: payment due within 30 days of receipt.")
    doc.save(path)
    doc.close()
    return path


@pytest.fixture(scope="session")
def docx_file(tmp_path_factory):
    import docx
    path = tmp_path_factory.mktemp("fixtures") / "report.docx"
    d = docx.Document()
    d.add_paragraph("Revenue grew across all regions.")
    table = d.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Region"
    table.cell(0, 1).text = "Revenue"
    table.cell(1, 0).text = "West"
    table.cell(1, 1).text = "1.2 Cr"
    d.save(path)
    return path


@pytest.fixture(scope="session")
def txt_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("fixtures") / "notes.txt"
    path.write_text("Plain text about a purchase of Rs 5000.", encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def scanned_pdf(tmp_path_factory):
    import pymupdf
    path = tmp_path_factory.mktemp("fixtures") / "scanned.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 400, 120), False)
    pix.clear_with(255)
    page.insert_image(pymupdf.Rect(50, 50, 450, 170), pixmap=pix)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture(scope="session")
def locked_pdf(tmp_path_factory):
    import pymupdf
    path = tmp_path_factory.mktemp("fixtures") / "locked.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 100), "secret")
    doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")
    doc.close()
    return path


@pytest.fixture(scope="session")
def empty_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("fixtures") / "empty.pdf"
    path.write_bytes(b"")
    return path


@pytest.fixture(scope="session")
def fake_pdf(tmp_path_factory):
    path = tmp_path_factory.mktemp("fixtures") / "fake.pdf"
    path.write_bytes(b"\xff\xd8\xff\xe0" + b"jpeg data")
    return path
