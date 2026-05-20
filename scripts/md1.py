import argparse
Parser_Proj_Info=argparse.ArgumentParser()
Parser_Proj_Info.add_argument('--input_dir',type=str,default='./')
Parser_Proj_Info.add_argument('--config_dir',type=str,default='./')
Parser_Proj_Info.add_argument('--dataname',type=str,default='dataname')
args_Proj_Info,_=Parser_Proj_Info.parse_known_args()


