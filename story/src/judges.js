/** The four ways of scoring a spot that competed on validation, in plain words. */
const JUDGES = {
  best_classifier: 'the single network from before',
  best_classifier_flips: 'the single network from before, shown every box and its mirror images',
  top3_classifiers: 'three networks of the same kind, with their scores averaged',
  top3_classifiers_flips: 'three networks of the same kind, each shown every box and its mirror images, with all scores averaged',
};

export function judgeInWords({ selected_variant: variant }) {
  return JUDGES[variant];
}
