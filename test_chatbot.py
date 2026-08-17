import re
import unittest


class TestChatbotPickleMode(unittest.TestCase):
    def test_word_map_file_opened_in_binary_mode(self):
        with open('chatbot.py') as f:
            source = f.read()
        # pickle.load requires a binary stream; ensure the source opens with 'rb'.
        self.assertIn("with open(sys.argv[1], 'rb') as f:", source)


if __name__ == '__main__':
