"""Learn common motion and infer a new person's IPA after short calibration."""
import argparse
import json
import torch

from lip3d import shared_speaker_motion as learning


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads',type=int,default=1)
    commands=parser.add_subparsers(dest='command',required=True)
    train=commands.add_parser('train')
    train.add_argument('--prepared-path',required=True)
    train.add_argument('--output',required=True)
    train.add_argument('--tasks',type=int,default=400)
    train.add_argument('--personal-size',type=int,default=4)
    train.add_argument('--learning-rate',type=float,default=.001)
    train.add_argument('--history',type=float,default=0.)
    train.add_argument('--nonlinear-size',type=int,default=32)
    train.add_argument('--contrast',choices=['conditional','sequence'],default='sequence')
    train.add_argument('--initialize-from')
    train.add_argument('--trajectory-checkpoint')
    train.add_argument('--trajectory-layers',type=int,default=3)
    train.add_argument('--personalization',choices=['subspace','matrix-normal'])
    train.add_argument('--timing-updates',type=int)
    train.add_argument('--autoregressive',action='store_true')
    train.add_argument('--personal-history',action='store_true')
    train.add_argument('--seed',type=int,default=8151)
    train.add_argument('--budget-seconds',type=float,default=180.)
    adapt=commands.add_parser('adapt')
    adapt.add_argument('--prepared-path',required=True)
    adapt.add_argument('--checkpoint',required=True)
    adapt.add_argument('--output',required=True)
    adapt.add_argument('--timing-updates',type=int)
    validate=commands.add_parser('validate-adaptation')
    validate.add_argument('--prepared-path',required=True)
    validate.add_argument('--checkpoint',required=True)
    validate.add_argument('--output',required=True)
    predict=commands.add_parser('predict')
    predict.add_argument('--manifest',required=True)
    predict.add_argument('--checkpoint',required=True)
    predict.add_argument('--output',required=True)
    predict.add_argument('--no-posteriors',dest='posteriors',action='store_false')
    predict.add_argument('--personal-samples',type=int,choices=[1,4,8],default=1)
    evaluate=commands.add_parser('evaluate')
    evaluate.add_argument('--prediction-directory',required=True)
    evaluate.add_argument('--references',required=True)
    evaluate.add_argument('--output',required=True)
    evaluate.add_argument('--checkpoint')
    evaluate.add_argument('--manifest')
    readings=commands.add_parser('score-readings')
    readings.add_argument('--manifest',required=True)
    readings.add_argument('--checkpoint',required=True)
    readings.add_argument('--readings',required=True)
    readings.add_argument('--output',required=True)
    args=vars(parser.parse_args())
    torch.set_num_threads(args.pop('threads'))
    command=args.pop('command').replace('-','_')
    print(json.dumps(getattr(learning,command)(**args),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
