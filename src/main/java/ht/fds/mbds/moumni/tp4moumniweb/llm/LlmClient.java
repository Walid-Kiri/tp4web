package ht.fds.mbds.moumni.tp4moumniweb.llm;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.loader.ClassPathDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.memory.ChatMemory;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.model.google.genai.GoogleGenAiChatModel;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.rag.query.router.LanguageModelQueryRouter;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import jakarta.enterprise.context.Dependent;

import java.io.Serializable;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

@Dependent
public class LlmClient implements Serializable {

    private String systemRole;
    private final Assistant assistant;
    private final ChatMemory chatMemory;

    public LlmClient() {
        ChatModel model = GoogleGenAiChatModel.builder()
                .apiKey(System.getenv("GEMINI_KEY"))
                .modelName("gemini-3.5-flash-lite")
                .logRequestsAndResponses(true)
                .build();

        EmbeddingModel modeleEmbeddings = new AllMiniLmL6V2EmbeddingModel();
        EmbeddingStore<TextSegment> magasinRag = ingererDocument("rag.pdf", modeleEmbeddings);
        EmbeddingStore<TextSegment> magasinLangChain4j = ingererDocument("langchain4j.pdf", modeleEmbeddings);

        ContentRetriever recuperateurRag = creerRecuperateur(magasinRag, modeleEmbeddings);
        ContentRetriever recuperateurLangChain4j = creerRecuperateur(magasinLangChain4j, modeleEmbeddings);

        Map<ContentRetriever, String> descriptions = new HashMap<>();
        descriptions.put(recuperateurRag, "Cours sur le fine-tuning et le RAG : ingestion, embeddings et recherche de passages.");
        descriptions.put(recuperateurLangChain4j, "Cours sur l’API Java LangChain4j : services IA, mémoire de conversation et modèles de prompts.");

        QueryRouter queryRouter = new LanguageModelQueryRouter(model, descriptions);
        RetrievalAugmentor retrievalAugmentor = DefaultRetrievalAugmentor.builder()
                .queryRouter(queryRouter)
                .build();

        this.chatMemory = MessageWindowChatMemory.withMaxMessages(20);
        this.assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(this.chatMemory)
                .retrievalAugmentor(retrievalAugmentor)
                .build();
    }

    public void setSystemRole(String systemRole) {
        this.systemRole = systemRole;
        this.chatMemory.clear();

        if (this.systemRole != null && !this.systemRole.isBlank()) {
            this.chatMemory.add(SystemMessage.from(this.systemRole));
        }
    }

    public String chat(String question) {
        return this.assistant.chat(question);
    }

    private static EmbeddingStore<TextSegment> ingererDocument(
            String nomDocument, EmbeddingModel modeleEmbeddings) {
        Document document = ClassPathDocumentLoader.loadDocument(
                nomDocument, new ApacheTikaDocumentParser());

        DocumentSplitter splitter = DocumentSplitters.recursive(300, 20);
        List<TextSegment> segments = splitter.split(document);
        List<Embedding> embeddings = modeleEmbeddings.embedAll(segments).content();

        EmbeddingStore<TextSegment> magasin = new InMemoryEmbeddingStore<>();
        magasin.addAll(embeddings, segments);
        return magasin;
    }

    private static ContentRetriever creerRecuperateur(
            EmbeddingStore<TextSegment> magasin, EmbeddingModel modeleEmbeddings) {
        return EmbeddingStoreContentRetriever.builder()
                .embeddingStore(magasin)
                .embeddingModel(modeleEmbeddings)
                .maxResults(2)
                .minScore(0.5)
                .build();
    }
}