# Handwritten Text Recognition & Cross-out Synthesis Toolkit

This repository accompanies our research work and provides implementations and usage pipelines for multiple Handwritten Text Recognition (HTR) models, along with a utility for synthetic cross-out generation on handwritten text images.

---

## ✏️ Cross-out Generator (Overview & Citation)

The cross-out generation module is based on prior work:

```bibtex
@inproceedings{heil2021strikethrough,
  title={Strikethrough removal from handwritten words using CycleGANs},
  author={Heil, Raphaela and Vats, Ekta and Hast, Anders},
  booktitle={International Conference on Document Analysis and Recognition},
  pages={572--586},
  year={2021},
  organization={Springer}
}
```

### Main Script

**`create_crossout.py`**  
This is the primary script used to generate synthetic cross-outs on handwritten text images.

It supports **7 types of cross-outs**:

- SINGLE_LINE (0)  
- DOUBLE_LINE (1)  
- DIAGONAL (2)  
- CROSS (3)  
- WAVE (4)  
- ZIG_ZAG (5)  
- SCRATCH (6)  

These variations help simulate realistic document editing and improve robustness of HTR models.

---
## ✏️ Blot_Cross

Blot cross was inspired by the paper 

```bibtex
@article{shonenkov2022handwritten,
  title={Handwritten text generation and strikethrough characters augmentation},
  author={Shonenkov, Alex Vladimirovich and Karachev, Denis Konstantinovich and Novopoltsev, Maxim Yurievich and Potanin, Mark Stanislavovich and Dimitrov, Denis Valer'evich and Chertok, Andrei Viktorovich},
  journal={Компьютерная оптика},
  volume={46},
  number={3},
  pages={455--464},
  year={2022},
  publisher={Федеральное государственное автономное образовательное учреждение высшего~…}
}
```
and their GiT: https://github.com/TheDenk/hwb/tree/main

<h3>Our contribution</h3>
The above mothod crates cross-outs in empty area too as describe in bellow.

<h4>Blot1</h4>
  
<b>Good sample</b>

![Good sample](sample_images/blot_1_img_good.png)

<b>Bad Sample</b>

![Bad sample](sample_images/blot_1_img_bad.png)


<h4>Blot2</h4>
  
As a solution, we calculate the most dense area which is more suitable to draw strikes.

![Dense Area](sample_images/blot_2_dense_area.png)

Then the cross-outs are drawn in the dense area.

![Cross-out in Dense Area](sample_images/blot_2_cross_out_in_dense.png)


![Cross-out by new method](sample_images/blot_2_img_good.png)



## 📖 Credits

This repository builds upon previously published work.  
Each model retains credit to its original authors within its respective directory.

If you use this repository, please also cite the original works referenced in each module.

---


## 🤝 Contributions

Contributions, issues, and suggestions are welcome.  
Feel free to open a pull request or issue for improvements.

---

## 📬 Contact

For questions or collaboration inquiries, please reach out via the repository issues or contact the author(s) of the accompanying paper.
