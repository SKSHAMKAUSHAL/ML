# Part 1: Project Overview, Functional Requirements, and Classes

> **Deliverables Covered:**
> 1. Project Introduction
> 2. Functional Requirements
> 3. List of Classes and Responsibilities

---

## 1. Project Introduction

An **Online Shopping System** is an e-commerce platform that allows customers to browse products, manage a shopping cart, place orders, and complete payments online, while enabling administrators to manage the product catalog.

From a **Software Architecture** perspective, designing this system using **UML (Unified Modeling Language)** before writing code helps us:
- **Visualize** the static structure of the system (classes, attributes, methods, and relationships) using a **Class Diagram**.
- **Model** the dynamic runtime behavior (how objects talk to each other over time) using **Sequence Diagrams**.
- **Eliminate ambiguity** early so developers, testers, and stakeholders share the exact same mental model.

### Architectural Assumptions (Design Decisions)
To keep the design clean, consistent, and practical for a Java-based object-oriented backend (e.g., Spring Boot / layered architecture):
1. **Authentication Sharing**: `Customer` and `Admin` both represent system users who log in with credentials (`email`, `password`). Therefore, they inherit from an abstract or base `User` class.
2. **One Active Cart per Customer**: Each `Customer` owns one persistent `Cart` (`1` to `1` or `0..1` created on registration/first add).
3. **Price Snapshot in `OrderItem`**: Product prices can change over time. When an order is placed, `OrderItem` stores `priceAtPurchase` (a snapshot of `Product.price`) so historical order totals remain accurate even if an `Admin` later updates `Product.price`.
4. **Simplified Payment Model**: Each `Order` has one associated `Payment` record (`1` to `1` in this simplified design).
5. **Controller / Service Separation in Sequence Diagrams**: While the Class Diagram focuses on the **domain model** (the 9 requested core classes), the Sequence Diagrams also include boundary/control/service participants (`Login Page`, `Auth Controller`, `Product Page`, `Cart Controller`, `Checkout Page`, `Order Controller`, `Product Service`, `Payment Service`, `Payment Gateway`, `Database`) to accurately show real-world request flow.

---

## 2. Functional Requirements

Below are the 12 core functional requirements mapped to the system components:

| Req # | Requirement Description | Primary Classes / Components Involved |
| :--- | :--- | :--- |
| **FR-1** | Customers can register and log in. | `User`, `Customer`, `AuthController` |
| **FR-2** | Admins can log in using their credentials. | `User`, `Admin`, `AuthController` |
| **FR-3** | Customer and Admin share common authentication information. | `User` (base class), `Customer`, `Admin` |
| **FR-4** | Customers can browse and search products. | `Customer`, `Product` |
| **FR-5** | Customers can add multiple products to their shopping cart. | `Customer`, `Cart`, `CartItem`, `Product` |
| **FR-6** | Customers can update product quantities or remove products from their cart. | `Cart`, `CartItem` |
| **FR-7** | Customers can place orders. | `Customer`, `Order`, `Cart` |
| **FR-8** | Every order contains one or more order items. | `Order`, `OrderItem` |
| **FR-9** | Each order has an associated payment. | `Order`, `Payment` |
| **FR-10** | Admins can add, update, and delete products. | `Admin`, `Product` |
| **FR-11** | Customers can view their previous orders. | `Customer`, `Order` |
| **FR-12** | The system should maintain product prices and order totals. | `Product`, `Cart`, `CartItem`, `Order`, `OrderItem` |

---

## 3. List of Classes and Responsibilities

The domain model consists of **9 core classes**. Each class follows the **Single Responsibility Principle (SRP)**—meaning every class has one clear job.

| # | Class Name | Role / Type | Core Responsibilities |
| :--- | :--- | :--- | :--- |
| **1** | `User` | Base / Parent Class (Abstract) | Stores shared authentication and identity data (`userId`, `name`, `email`, `passwordHash`, `createdAt`) and defines common session operations (`login()`, `logout()`, `updateProfile()`). |
| **2** | `Customer` | Subclass of `User` | Represents a shopper. Stores shipping/billing details (`shippingAddress`, `phone`), owns a `Cart`, browses `Product`s, places `Order`s, and views order history. |
| **3** | `Admin` | Subclass of `User` | Represents a system administrator. Stores admin metadata (`adminCode`, `department`) and manages the product catalog (add, update, delete `Product`s). |
| **4** | `Product` | Entity Class | Represents an item for sale. Tracks `productId`, `name`, `description`, `price`, `stockQuantity`, and `category`, and handles stock checks and updates. |
| **5** | `Cart` | Container / Aggregate Root | Represents a customer's active shopping cart. Holds `CartItem`s, calculates `totalAmount`, and provides methods to add, update, remove, or clear items. |
| **6** | `CartItem` | Part / Owned Entity | Represents a single product line inside a `Cart` along with its `quantity` and computed `subtotal`. Cannot meaningfully exist without its parent `Cart`. |
| **7** | `Order` | Container / Aggregate Root | Represents a finalized purchase. Tracks `orderId`, `orderDate`, `status` (e.g., `PENDING`, `CONFIRMED`, `PAYMENT_FAILED`), `totalAmount`, `shippingAddress`, its `OrderItem`s, and its `Payment`. |
| **8** | `OrderItem` | Part / Owned Entity | Represents a purchased line item inside an `Order`. Snapshots `quantity` and `priceAtPurchase` so historical orders are immune to future product price changes. |
| **9** | `Payment` | Entity Class | Represents the financial transaction for an `Order`. Tracks `paymentId`, `amount`, `paymentMethod`, `paymentStatus`, `transactionId`, and `paymentDate`. |
