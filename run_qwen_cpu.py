from transformers import TextStreamer, AutoTokenizer, AutoModelForCausalLM

# 模型路径
model_name = "/mnt/data/Qwen-7B-Chat" 
prompt = "请说出以下两句话区别在哪里? 1、冬天:能穿多少穿多少 2、夏天:能穿多少穿多少"

# 加载分词器和模型
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True
)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    trust_remote_code=True,
    torch_dtype="auto"
).eval()

# 处理输入并输出回答
inputs = tokenizer(prompt, return_tensors="pt").input_ids
streamer = TextStreamer(tokenizer)
print("\n==== 模型的回答 ====\n")
outputs = model.generate(inputs, streamer=streamer, max_new_tokens=300)