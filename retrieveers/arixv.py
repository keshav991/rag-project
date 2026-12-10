import arxiv
from typing import List, Iterator, Optional
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


class ArxivRetrieverFixed(BaseRetriever):
    """Retriever for ArXiv compatible with `arxiv` python package >= 3.0.0."""

    load_max_docs: int = 100
    get_full_documents: bool = False
    top_k_results: int = 3
    ARXIV_MAX_QUERY_LENGTH: int = 300
    load_all_available_meta: bool = False
    doc_content_chars_max: Optional[int] = 4000
    continue_on_failure: bool = False

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        if self.get_full_documents:
            return list(self._lazy_load_full(query))
        else:
            return self._get_summaries_as_docs(query)

    def _get_summaries_as_docs(self, query: str) -> List[Document]:
        try:
            results = self._fetch_results(query)
        except (arxiv.ArxivError, arxiv.UnexpectedEmptyPageError, arxiv.HTTPError) as ex:
            return [Document(page_content=f"Arxiv exception: {ex}")]

        docs = [
            Document(
                page_content=result.summary,
                metadata={
                    "Entry ID": result.entry_id,
                    "Published": result.updated.date(),
                    "Title": result.title,
                    "Authors": ", ".join(a.name for a in result.authors),
                },
            )
            for result in results
        ]
        return docs

    def _fetch_results(self, query: str) -> List[arxiv.Result]:
        search = arxiv.Search(
            query=query[: self.ARXIV_MAX_QUERY_LENGTH],
            max_results=self.top_k_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        client = arxiv.Client()
        return list(client.results(search))

    def _lazy_load_full(self, query: str) -> Iterator[Document]:
        try:
            import fitz
        except ImportError:
            raise ImportError(
                "PyMuPDF package not found, please install it with `pip install pymupdf`"
            )

        try:
            results = self._fetch_results(query)
        except (arxiv.ArxivError, arxiv.UnexpectedEmptyPageError, arxiv.HTTPError) as ex:
            return

        for result in results:
            try:
                doc_file_name: str = result.download_pdf()
                with fitz.open(doc_file_name) as doc_file:
                    text: str = "".join(page.get_text() for page in doc_file)
            except (FileNotFoundError, fitz.fitz.FileDataError):
                continue
            except Exception as e:
                if self.continue_on_failure:
                    continue
                else:
                    raise e

            if self.load_all_available_meta:
                extra_metadata = {
                    "entry_id": result.entry_id,
                    "published_first_time": str(result.published.date()),
                    "comment": result.comment,
                    "journal_ref": result.journal_ref,
                    "doi": result.doi,
                    "primary_category": result.primary_category,
                    "categories": result.categories,
                    "links": [link.href for link in result.links],
                }
            else:
                extra_metadata = {}

            metadata = {
                "Published": str(result.updated.date()),
                "Title": result.title,
                "Authors": ", ".join(a.name for a in result.authors),
                "Summary": result.summary,
                **extra_metadata,
            }

            yield Document(
                page_content=text[: self.doc_content_chars_max]
                if self.doc_content_chars_max
                else text,
                metadata=metadata,
            )
            import os

            os.remove(doc_file_name)


# create the retriever
retriever = ArxivRetrieverFixed(
    top_k_results=2,  # number of papers to retrieve
    load_all_available_meta=True,
)

# query arxiv
docs = retriever.invoke("large language models")

# print results
for i, doc in enumerate(docs):
    print(f"\nResult {i+1}")
    print("Title:", doc.metadata.get("Title"))
    print("Authors:", doc.metadata.get("Authors"))
    print("Summary:", doc.page_content)
