//! Total transducer cost: the transducer (indel) log-likelihood plus a
//! substitution model on the same ancestral alignment.

use std::fmt::Display;

use crate::alignment::AncestralAlignment;
use crate::evolutionary_models::FreqVector;
use crate::likelihood::{ModelSearchCost, ParamRange, TreeSearchCost};
use crate::phylo_info::PhyloInfo;
use crate::substitution_models::{QMatrix, SubstModel, SubstitutionCost, SubstitutionCostBuilder};
use crate::transducer::{Transducer, TransducerIndelCost, TransducerIndelCostBuilder};
use crate::tree::Tree;

/// A [`TransducerIndelCost`] combined with a substitution model.
///
/// The total log-likelihood is the sum of the transducer indel log-likelihood and
/// the substitution log-likelihood on the same ancestral alignment.
#[derive(Clone, Debug)]
pub struct TransducerCost<Q: QMatrix + Display, T: Transducer, AA: AncestralAlignment> {
    indel_cost: TransducerIndelCost<T, AA>,
    subst_cost: SubstitutionCost<Q, AA>,
}

impl<Q: QMatrix, T: Transducer, AA: AncestralAlignment> Display for TransducerCost<Q, T, AA> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} and {}",
            self.indel_cost.model(),
            self.subst_cost.model.qmatrix
        )
    }
}

impl<Q: QMatrix, T: Transducer, AA: AncestralAlignment> ModelSearchCost
    for TransducerCost<Q, T, AA>
{
    fn cost(&self) -> f64 {
        ModelSearchCost::cost(&self.indel_cost) + ModelSearchCost::cost(&self.subst_cost)
    }

    fn param_count(&self) -> usize {
        self.indel_cost.param_count() + self.subst_cost.param_count()
    }

    fn param(&self, idx: usize) -> f64 {
        let n_indel = self.indel_cost.param_count();
        if idx < n_indel {
            return self.indel_cost.param(idx);
        }
        self.subst_cost.param(idx - n_indel)
    }

    fn set_param(&mut self, idx: usize, value: f64) {
        let n_indel = self.indel_cost.param_count();
        if idx < n_indel {
            self.indel_cost.set_param(idx, value);
            return;
        }
        self.subst_cost.set_param(idx - n_indel, value);
    }

    fn param_range(&self, idx: usize) -> ParamRange {
        let n_indel = self.indel_cost.param_count();
        if idx < n_indel {
            return self.indel_cost.param_range(idx);
        }
        self.subst_cost.param_range(idx - n_indel)
    }

    fn set_freqs(&mut self, freqs: FreqVector) -> crate::Result<()> {
        self.subst_cost.set_freqs(freqs)
    }

    fn empirical_freqs(&self) -> FreqVector {
        self.subst_cost.info.freqs()
    }

    fn freqs(&self) -> &FreqVector {
        self.subst_cost.freqs()
    }
}

impl<Q: QMatrix, T: Transducer, AA: AncestralAlignment> TreeSearchCost
    for TransducerCost<Q, T, AA>
{
    fn cost(&self) -> f64 {
        TreeSearchCost::cost(&self.indel_cost) + TreeSearchCost::cost(&self.subst_cost)
    }

    fn update_tree(&mut self, tree: Tree) {
        self.indel_cost.update_tree(tree.clone());
        self.subst_cost.update_tree(tree);
    }

    fn tree(&self) -> &Tree {
        self.indel_cost.tree()
    }
}

impl<Q: QMatrix, T: Transducer, AA: AncestralAlignment> TransducerCost<Q, T, AA> {
    /// The transducer (indel) model.
    pub fn model(&self) -> &T {
        self.indel_cost.model()
    }

    /// The tree and ancestral alignment.
    pub fn phylo(&self) -> &PhyloInfo<AA> {
        self.indel_cost.phylo()
    }
}

/// Builder for [`TransducerCost`].
pub struct TransducerCostBuilder<T: Transducer, Q: QMatrix, AA: AncestralAlignment> {
    model: T,
    subst_model: SubstModel<Q>,
    phylo: PhyloInfo<AA>,
}

impl<T: Transducer, Q: QMatrix, AA: AncestralAlignment> TransducerCostBuilder<T, Q, AA> {
    pub fn new(model: T, subst_model: SubstModel<Q>, phylo: PhyloInfo<AA>) -> Self {
        Self {
            model,
            subst_model,
            phylo,
        }
    }

    pub fn build(self) -> crate::Result<TransducerCost<Q, T, AA>> {
        let indel_cost = TransducerIndelCostBuilder::new(self.model, self.phylo.clone()).build();
        let subst_cost = SubstitutionCostBuilder::new(self.subst_model, self.phylo).build()?;
        Ok(TransducerCost {
            indel_cost,
            subst_cost,
        })
    }
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use approx::assert_relative_eq;

    use super::*;
    use crate::alignment::{AncestralAlignment, Sequences, MASA};
    use crate::likelihood::ModelSearchCost;
    use crate::tkf_model::transducer::MyTKFTransducer;
    use crate::{record_wo_desc as record, tree};

    #[test]
    fn combined_cost_is_indel_plus_substitution() {
        use crate::substitution_models::{dna_models::JC69, SubstModel, SubstitutionCostBuilder};

        let tree = tree!("((A:1.0,B:1.0)I:1.0);");
        let seqs = Sequences::new_unchecked(vec![
            record!("A", b"ACGT"),
            record!("B", b"AC-T"),
            record!("I", b"ACGT"),
        ]);
        let phylo = MASA::from_aligned_with_ancestral(seqs, tree).unwrap();

        let model = MyTKFTransducer::default();
        let subst = SubstModel::<JC69>::new(&[0.25; 4], &[]).unwrap();
        let combined = TransducerCostBuilder::new(model.clone(), subst.clone(), phylo.clone())
            .build()
            .unwrap();
        let indel = TransducerIndelCostBuilder::new(model, phylo.clone()).build();
        let subst_cost = SubstitutionCostBuilder::new(subst, phylo).build().unwrap();

        assert_relative_eq!(
            ModelSearchCost::cost(&combined),
            indel.logl() + ModelSearchCost::cost(&subst_cost),
            epsilon = 1e-10
        );
    }

    #[test]
    fn combined_cost_supports_rspr_updates() {
        use crate::likelihood::TreeSearchCost;
        use crate::optimisers::{rooted_spr, Compatible, RsprOptimiser};
        use crate::substitution_models::{dna_models::JC69, SubstModel};

        fn assert_compatible<C: Compatible<RsprOptimiser>>() {}
        assert_compatible::<TransducerCost<JC69, MyTKFTransducer, MASA>>();

        let tree = tree!("(((A:1.0,B:1.0)I1:1.0,C:1.0)I2:1.0,(D:1.0,E:1.0)I3:1.0)R;");
        let seqs = Sequences::new_unchecked(vec![
            record!("R", b"A--AA"),
            record!("I2", b"A---A"),
            record!("I3", b"A-AA-"),
            record!("I1", b"AA--A"),
            record!("A", b"AA--A"),
            record!("B", b"AA--A"),
            record!("C", b"A----"),
            record!("D", b"A-AA-"),
            record!("E", b"A-AA-"),
        ]);
        let phylo = MASA::from_aligned_with_ancestral(seqs, tree).unwrap();
        phylo.check_dollos_constraint().unwrap();
        let model = MyTKFTransducer::default();
        let subst = SubstModel::<JC69>::new(&[0.25; 4], &[]).unwrap();
        let mut combined = TransducerCostBuilder::new(model.clone(), subst.clone(), phylo)
            .build()
            .unwrap();
        let _ = TreeSearchCost::cost(&combined);

        let prune = combined.phylo().tree.by_id("A").idx;
        let regraft = combined.phylo().tree.by_id("D").idx;
        let new_tree = rooted_spr(&combined.phylo().tree, &prune, &regraft).unwrap();
        combined.update_tree(new_tree);

        combined.phylo().check_dollos_constraint().unwrap();
        let after = TreeSearchCost::cost(&combined);
        assert!(after.is_finite());
        let fresh = TransducerCostBuilder::new(model, subst, combined.phylo().clone())
            .build()
            .unwrap();
        assert_relative_eq!(after, TreeSearchCost::cost(&fresh), epsilon = 1e-8);
    }
}
