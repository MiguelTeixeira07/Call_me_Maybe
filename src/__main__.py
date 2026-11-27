from .parser import (
    ArgumentParser,
    InputFileParser,
    FuncDefData,
    FuncDefParser,
    Args
)
from .generator import Func, FunctionCaller, Utils


def main() -> None:
    """ import json
    from llm_sdk.llm_sdk import Small_LLM_Model

    model = Small_LLM_Model()

    tokenizer_path = model.get_path_to_tokenizer_file()

    with open(tokenizer_path, 'r', encoding='utf-8') as file:
        tokenizer_data = json.load(file)

    # List special tokens and their IDs
    special_tokens = [
        token for token in tokenizer_data.get('added_tokens', [])
        if token.get('special', False)
    ]

    for token in special_tokens:
        print(f'{token["content"]}: {token["id"]}')

    print('\nPost-processor:')
    print(json.dumps(tokenizer_data.get('post_processor'), indent=2)) """

    argParser: ArgumentParser = ArgumentParser()
    args: Args = argParser.get_args()

    functionParser: FuncDefParser = FuncDefParser(filename=args.func_def_file)
    promptParser: InputFileParser = InputFileParser(filename=args.input_file)

    functionParser.validate_file()
    functions: list[FuncDefData] = functionParser.get_data()

    promptParser.validate_file()
    prompts: list[str] = promptParser.get_data()

    output_content: list[Func] = FunctionCaller.run(functions, prompts)

    Utils.write_json_output(output_content, args.output_file)


if __name__ == '__main__':
    #try:
    main()
    #except BaseException as e:
        #print(e)
