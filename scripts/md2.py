import argparse
Parser=argparse.ArgumentParser()
Parser.add_argument('--arg2',type=str,default='./data/')
Parser.add_argument('--input_dir',type=str,default='./data/')
Parser.add_argument('--config_dir',type=str,default='./data/')
Parser.add_argument('--dataname',type=str,default='dataname')
args,_=Parser.parse_known_args()
print("md2 arg2:")
print(args.arg2)
