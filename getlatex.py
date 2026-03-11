import matplotlib.pyplot as plt
import re
from word2number import w2n
import matplotlib.pyplot as plt



def text_to_math_expr(s: str) -> str:

    s = s.lower().strip()


    for word in s.split():
        try:
            num = w2n.word_to_num(word)
        except ValueError:
            num = None

        if num is not None:
            
            s = re.sub(r'\b' + word + r'\b', str(num), s)

    s = re.sub(r'\b(open|left)\s+(parenthes[ei]s|bracket)\b', '(', s)
    s = re.sub(r'\b(close|right)\s+(parenthes[ei]s|bracket)\b', ')', s)

    s = re.sub(r'\b(is equal to|equals to|equals|is equals to)\b', '=', s)
    s = re.sub(r'\bplus\b', '+', s)
    s = re.sub(r'\bminus\b', '-', s)
    s = re.sub(r'\btimes\b', r'\\times', s)


    s = re.sub(r'\bsquared\b', '^2', s)
    s = re.sub(r'\bcubed\b',   '^3', s)

    s = re.sub(r'(\d+)\s+([a-z])', r'\1\2', s)

    s = re.sub(r'\s+', ' ', s)

    
    ops = ['+', '-', '=', '^', '\\times', '(', ')']
    for op in ops:
        s = s.replace(f' {op} ', op)
        s = s.replace(f' {op}', op)
        s = s.replace(f'{op} ', op)


    s = s.replace(' =', '=').replace('= ', '=')
    s = s.strip()

    return s


def show_equation(text: str, fontsize=24, fig_width=7, fig_height=2.2):

    math_str = text_to_math_expr(text)
    display_latex = f"${math_str}$"

    fig = plt.figure(figsize=(fig_width, fig_height))
    ax = fig.add_axes([0.04, 0.08, 0.92, 0.84])
    ax.axis('off')

    ax.text(0.5, 0.5,
            display_latex,
            fontsize=fontsize,
            ha='center',
            va='center',
            transform=ax.transAxes)

    plt.title("Equation", fontsize=fontsize-6, pad=8, alpha=0.75)
    plt.tight_layout()
    plt.show()



if __name__ == "__main__":
    test_sentences = [
        "two x squared minus three x plus one equals zero",
        "x squared plus five equals to 7",
        "open parenthesis two x plus three close parenthesis squared equals five",
        "left parenthesis x minus y right parenthesis cubed equals zero",
        "three times open bracket x plus four close bracket minus two equals twelve",
    ]

    for sentence in test_sentences:
        print(f"Input : {sentence}")
        print(f"Parsed: {text_to_math_expr(sentence)}")
        print("-" * 65)
        show_equation(sentence, fontsize=26)