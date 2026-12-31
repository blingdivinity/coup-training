# One seat, two networks: `early` plays while three or four are alive and never changes; `late` plays the final two and is the only one that learns.
# Both follow the whole game with their own memory, so the specialist knows the history when it takes over. Nothing here is hidden information.
import sys;sys.path.insert(0,'/root/judge/lab/train')
import torch
from model import Policy
class Relay(Policy):
 def __init__(self,early,late):
  torch.nn.Module.__init__(self)
  assert type(early) is Policy and type(late) is Policy and early.architecture==late.architecture and early.image is None
  self.early,self.late=early.requires_grad_(False),late;self.architecture=dict(late.architecture);self.image=None;self.coup=late.coup
  self.half=late.memory_width;self.memory_width=2*self.half
 @property
 def evidence(self):return self.late.evidence
 @property
 def contains(self):return self.late.contains
 def parameters(self,recurse=True):return self.late.parameters(recurse)
 def forward(self,x,memory=None,*,order=None,return_hand_logits=False):
  a,b=(None,None)if memory is None else(memory[:,:,:self.half].contiguous(),memory[:,:,self.half:].contiguous())
  with torch.no_grad():e=self.early(x,a,order=order,return_hand_logits=return_hand_logits)
  l=self.late(x,b,order=order,return_hand_logits=return_hand_logits)
  duel=(x.people[:,:,3]>0).sum(1)==2
  pick=lambda i:torch.where(duel.view(-1,*[1]*(l[i].dim()-1)),l[i],e[i])
  return pick(0),pick(1),torch.cat((e[2],l[2]),-1),pick(3)
