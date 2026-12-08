import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Base64;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;

import org.apache.lucene.analysis.en.EnglishAnalyzer;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.SortedDocValuesField;
import org.apache.lucene.document.StoredField;
import org.apache.lucene.document.TextField;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.Term;
import org.apache.lucene.search.BooleanClause;
import org.apache.lucene.search.BooleanQuery;
import org.apache.lucene.search.BoostQuery;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.Sort;
import org.apache.lucene.search.SortField;
import org.apache.lucene.search.TermQuery;
import org.apache.lucene.search.similarities.BM25Similarity;
import org.apache.lucene.store.ByteBuffersDirectory;
import org.apache.lucene.util.BytesRef;

public class LuceneSentences {
    private static final String FIELD = "contents";
    private static final BM25Similarity BM25 = new BM25Similarity(0.9f, 0.4f);
    private static final Sort SORT = new Sort(SortField.FIELD_SCORE,
            new SortField("id", SortField.Type.STRING));

    private static String decode(String text) {
        return new String(Base64.getDecoder().decode(text), StandardCharsets.UTF_8);
    }

    private static BooleanQuery query(EnglishAnalyzer analyzer, String text) throws Exception {
        Map<String, Integer> counts = new HashMap<>();
        try (var tokens = analyzer.tokenStream(FIELD, text)) {
            var term = tokens.addAttribute(CharTermAttribute.class);
            tokens.reset();
            while (tokens.incrementToken()) {
                counts.merge(term.toString(), 1, Integer::sum);
            }
            tokens.end();
        }
        var query = new BooleanQuery.Builder();
        for (var entry : counts.entrySet()) {
            var terms = new TermQuery(new Term(FIELD, entry.getKey()));
            query.add(new BoostQuery(terms, entry.getValue()), BooleanClause.Occur.SHOULD);
        }
        return query.build();
    }

    public static void main(String[] args) throws Exception {
        var index = new LinkedHashMap<String, ByteBuffersDirectory>();
        var readers = new LinkedHashMap<String, DirectoryReader>();
        try (var analyzer = new EnglishAnalyzer()) {
            var writers = new LinkedHashMap<String, IndexWriter>();
            try (var sentences = Files.newBufferedReader(Path.of(args[0]))) {
                for (String line; (line = sentences.readLine()) != null;) {
                    var fields = line.split("\t", -1);
                    String article = fields[0];
                    if (!writers.containsKey(article)) {
                        var directory = new ByteBuffersDirectory();
                        index.put(article, directory);
                        writers.put(article, new IndexWriter(directory,
                                new IndexWriterConfig(analyzer).setSimilarity(BM25)));
                    }
                    var doc = new Document();
                    doc.add(new StoredField("sid", Integer.parseInt(fields[1])));
                    doc.add(new SortedDocValuesField("id", new BytesRef("sent_" + fields[1])));
                    doc.add(new TextField(FIELD, decode(fields[2]), Field.Store.NO));
                    writers.get(article).addDocument(doc);
                }
            } finally {
                for (var writer : writers.values()) {
                    writer.close();
                }
            }
            var searchers = new LinkedHashMap<String, IndexSearcher>();
            for (var entry : index.entrySet()) {
                var reader = DirectoryReader.open(entry.getValue());
                readers.put(entry.getKey(), reader);
                var searcher = new IndexSearcher(reader);
                searcher.setSimilarity(BM25);
                searchers.put(entry.getKey(), searcher);
            }
            try (var claims = Files.newBufferedReader(Path.of(args[1]));
                 var results = Files.newBufferedWriter(Path.of(args[2]))) {
                for (String line; (line = claims.readLine()) != null;) {
                    var fields = line.split("\t", -1);
                    var searcher = searchers.get(fields[1]);
                    var start = System.nanoTime();
                    var matches = searcher.search(query(analyzer, decode(fields[2])), 60, SORT, true);
                    var elapsed = System.nanoTime() - start;
                    results.write(fields[0] + "\t" + elapsed);
                    for (var match : matches.scoreDocs) {
                        var stored = searcher.storedFields().document(match.doc);
                        results.write("\t" + stored.get("sid") + ":" + match.score);
                    }
                    results.newLine();
                }
            }
        } finally {
            for (var reader : readers.values()) {
                reader.close();
            }
            for (var directory : index.values()) {
                directory.close();
            }
        }
    }
}
