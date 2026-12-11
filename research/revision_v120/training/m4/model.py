"""Plain baseline continuation with a fresh 120-epoch polynomial LR cycle."""
import os
from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import nnUNetTrainer_250epochs

class M4Baseline120(nnUNetTrainer_250epochs):
    def __init__(self, plans, configuration, fold, dataset_json, device):
        super().__init__(plans,configuration,fold,dataset_json,device)
        self.num_epochs=120
        self.initial_lr=.001
        self.save_every=1

    def save_checkpoint(self, filename):
        tmp=str(filename)+'.partial'
        super().save_checkpoint(tmp)
        os.replace(tmp,filename)

