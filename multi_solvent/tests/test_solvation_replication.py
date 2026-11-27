from ensol.run_solvation_replication import validation_gate


def test_gate_compares_against_the_stronger_aqueous_control():
    def pairs(deltas,mae_delta=-.01):
        return [{'aqueous_validation':{'rmse':.83,'mae':.60},
                 'solvation_validation':{'rmse':.83+delta,'mae':.60+mae_delta}} for delta in deltas]
    assert validation_gate(pairs([-.01,-.02,-.005]))
    assert not validation_gate(pairs([-.05,-.05,.001]))
    assert not validation_gate(pairs([-.01,-.02,-.005],mae_delta=.01))
    assert not validation_gate(pairs([-.01,-.02]))
