from transformers import AutoTokenizer, AutoModel

model_name = "/mnt/data/chatglm3-6b"
prompt = "请说出以下两句话区别在哪里? 1、冬天:能穿多少穿多少 2、夏天:能穿多少穿多少"

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, trust_remote_code=True).float().eval()

# 重点就在这一行，先把问题打印出来
print(f"\n==== 测试问题 ====\n{prompt}")
print("\n==== 智谱(ChatGLM3)的回答 ====\n")

response, history = model.chat(tokenizer, prompt, history=[])
print(response)
