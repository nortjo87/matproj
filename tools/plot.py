import numpy as np
import torch
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.preprocessing import LabelBinarizer

@torch.no_grad()
def _gnn_predict(model,loader,device):
    model.eval()
    y_true = []
    y_pred = []
    y_score = []

    for data in loader:
        data = data.to(device)
        out = model(data)
        prob = torch.softmax(out,dim=1)
        pred = prob.argmax(dim=1)

        y_true.extend(data.y.view(-1).cpu().numpy())
        y_pred.extend(pred.cpu().numpy())
        y_score.extend(prob.detach().cpu().numpy())

    return np.array(y_true),np.array(y_pred),np.array(y_score)

def conf_matrix(model,X=None,y=None,loader=None,device=None,title=None,inner_font_size=12,outer_font_size=12):
    if loader is not None:
        y_true,y_pred,_ = _gnn_predict(model,loader,device)
    else:
        y_true = y.values if hasattr(y,"values") else np.asarray(y)
        y_pred = model.predict(X)

    label_map = {
        0:"A",1:"B",2:"C",3:"D",
        "0":"A","1":"B","2":"C","3":"D"
    }

    y_true_plot = np.array([label_map.get(v,v) for v in y_true])
    y_pred_plot = np.array([label_map.get(v,v) for v in y_pred])

    labels = np.unique(np.concatenate([y_true_plot,y_pred_plot]))

    cm = confusion_matrix(
        y_true_plot,
        y_pred_plot,
        labels=labels
    )

    n = len(labels)

    figsize = (
        max(6,n * 0.6),
        max(5,n * 0.5)
    )

    fig,ax = plt.subplots(figsize=figsize)

    im = ax.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    fig.colorbar(im,ax=ax)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))

    ax.set_xticklabels(labels,fontsize=outer_font_size)
    ax.set_yticklabels(labels,fontsize=outer_font_size)

    ax.set_xlabel("Predicted",fontsize=outer_font_size)
    ax.set_ylabel("Actual",fontsize=outer_font_size)

    if title:
        ax.set_title(title,fontsize=outer_font_size)

    plt.setp(ax.get_xticklabels(),ha="right")

    thresh = cm.max() / 2. if cm.max() > 0 else 0.5

    for i in range(n):
        for j in range(n):
            color = "white" if cm[i,j] > thresh else "black"

            ax.text(
                j,
                i,
                f"{cm[i,j]:d}",
                ha="center",
                va="center",
                color=color,
                fontsize=inner_font_size
            )

    plt.tight_layout()

    return fig,ax

def plot_pr_auc(model,X=None,y=None,loader=None,device=None,title=None,inner_font_size=12,outer_font_size=12):
    if loader is not None:
        y_true,_,y_score = _gnn_predict(model,loader,device)

    else:
        y_true = y.values if hasattr(y,"values") else np.asarray(y)

        if hasattr(model,"predict_proba"):
            y_score = model.predict_proba(X)

        elif hasattr(model,"decision_function"):
            y_score = model.decision_function(X)

        else:
            raise ValueError(
                "Model harus mendukung predict_proba atau decision_function"
            )

    if y_score.ndim == 1:
        y_score = y_score.reshape(-1,1)

    lb = LabelBinarizer()

    y_bin = lb.fit_transform(y_true)

    if y_bin.ndim == 1:
        y_bin = y_bin.reshape(-1,1)

    if y_bin.shape[1] == 1 and y_score.shape[1] == 2:
        y_score = y_score[:,1].reshape(-1,1)

    label_map = {
        0:"A",1:"B",2:"C",3:"D",
        "0":"A","1":"B","2":"C","3":"D"
    }

    fig,ax = plt.subplots(figsize=(7,6))

    if y_bin.shape[1] == 1:
        precision,recall,_ = precision_recall_curve(
            y_bin.ravel(),
            y_score.ravel()
        )

        ap = average_precision_score(y_bin,y_score)

        ax.plot(
            recall,
            precision,
            lw=2,
            label=f"PR curve (AP={ap:.3f})"
        )

    else:
        for i,class_label in enumerate(lb.classes_):

            if i >= y_score.shape[1]:
                continue

            precision,recall,_ = precision_recall_curve(
                y_bin[:,i],
                y_score[:,i]
            )

            ap = average_precision_score(
                y_bin[:,i],
                y_score[:,i]
            )

            display_label = label_map.get(
                class_label,
                class_label
            )

            ax.plot(
                recall,
                precision,
                lw=2,
                label=f"{display_label} (AP={ap:.3f})"
            )

        if y_score.shape[1] == y_bin.shape[1]:
            ap_micro = average_precision_score(
                y_bin,
                y_score,
                average="micro"
            )

            precision,recall,_ = precision_recall_curve(
                y_bin.ravel(),
                y_score.ravel()
            )

            ax.plot(
                recall,
                precision,
                color="k",
                lw=1.5,
                linestyle="--",
                label=f"micro-average (AP={ap_micro:.3f})"
            )

    ax.set_xlabel("Recall",fontsize=outer_font_size)
    ax.set_ylabel("Precision",fontsize=outer_font_size)

    if title:
        ax.set_title(title,fontsize=outer_font_size)

    ax.tick_params(axis="both",labelsize=outer_font_size)
    ax.legend(fontsize=inner_font_size,loc="best")

    plt.tight_layout()

    return fig,ax


def plot_loss_curve(
    history,
    title="Loss Curve",
    figsize=(8, 5),
    train_label="Train Loss",
    test_label="Test Loss",
    inner_font_size=12,
    outer_font_size=12
):

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(
        history["train_loss"],
        label=train_label,
        linewidth=2
    )

    ax.plot(
        history["test_loss"],
        label=test_label,
        linewidth=2
    )

    ax.set_xlabel(
        "Epoch",
        fontsize=outer_font_size
    )

    ax.set_ylabel(
        "Loss",
        fontsize=outer_font_size
    )

    ax.set_title(
        title,
        fontsize=outer_font_size
    )

    ax.tick_params(
        axis="both",
        labelsize=outer_font_size
    )

    ax.legend(
        fontsize=inner_font_size
    )

    ax.grid(True)

    plt.tight_layout()

    return fig, ax