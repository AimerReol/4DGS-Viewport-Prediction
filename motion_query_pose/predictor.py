from .motion_query_predictor import Predictor as Original
# Full 和 NoRender 都沿用头动条件查询；两者的区别由训练循环中的贡献图损失决定。
class Predictor(Original):
 def __init__(self,method='Baseline',seed=0):

  if method not in ['Baseline','RenderFull','NoRender','Full']:raise ValueError(method)
  super().__init__('MotionQuery')
  self.loss_variant=method
