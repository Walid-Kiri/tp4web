package ht.fds.mbds.moumni.tp4moumniweb.llm;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.loader.ClassPathDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.rag.query.router.LanguageModelQueryRouter;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import jakarta.annotation.PostConstruct;
import jakarta.enterprise.context.ApplicationScoped;

import java.util.List;
import java.util.Map;

@ApplicationScoped
public class SourcesRag {

    private Map<ContentRetriever, String> descriptions;

    @PostConstruct
    void initialiser() {
        EmbeddingModel modeleEmbeddings = new AllMiniLmL6V2EmbeddingModel();
        ContentRetriever coursRag = creerRecuperateur("rag.pdf", modeleEmbeddings);
        ContentRetriever coursLangChain4j = creerRecuperateur("langchain4j.pdf", modeleEmbeddings);

        descriptions = Map.of(
                coursRag, "Cours sur le fine-tuning et le RAG : ingestion, embeddings et recherche de passages.",
                coursLangChain4j, "Cours sur l’API Java LangChain4j : services IA, mémoire de conversation et modèles de prompts.");
    }

    private ContentRetriever creerRecuperateur(String fichierPdf, EmbeddingModel modeleEmbeddings) {
        Document document = ClassPathDocumentLoader.loadDocument(
                fichierPdf, new ApacheTikaDocumentParser(), SourcesRag.class.getClassLoader());
        List<TextSegment> segments = DocumentSplitters.recursive(300, 20).split(document);
        List<Embedding> embeddings = modeleEmbeddings.embedAll(segments).content();

        EmbeddingStore<TextSegment> magasin = new InMemoryEmbeddingStore<>();
        magasin.addAll(embeddings, segments);

        return EmbeddingStoreContentRetriever.builder()
                .embeddingStore(magasin)
                .embeddingModel(modeleEmbeddings)
                .maxResults(2)
                .minScore(0.5)
                .build();
    }

    public QueryRouter creerRouteur(ChatModel modele) {
        return new LanguageModelQueryRouter(modele, descriptions);
    }
}