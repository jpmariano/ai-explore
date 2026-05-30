import ai.djl.Application;
import ai.djl.huggingface.translator.TextGenerationTranslator;
import ai.djl.inference.Predictor;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ZooModel;

public class Main {
    public static void main(String[] args) throws Exception {
        Criteria<String, String> criteria =
            Criteria.builder()
                .setTypes(String.class, String.class)
                .optApplication(Application.NLP.TEXT_GENERATION)
                .optModelUrls("djl://ai.djl.huggingface.pytorch/gpt2")
                .optTranslator(TextGenerationTranslator.builder().build())
                .build();

        try (ZooModel<String, String> model = criteria.loadModel();
             Predictor<String, String> predictor = model.newPredictor()) {

            String output = predictor.predict("Artificial intelligence is");
            System.out.println(output);
        }
    }
}